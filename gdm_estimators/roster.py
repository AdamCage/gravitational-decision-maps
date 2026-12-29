"""Three anonymous sensor slots, one fixed assignment within a calibration session."""
from itertools import permutations
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted

PERMS = np.asarray(list(permutations(range(3))),dtype=int)
STATES = np.indices((4,4,4)).reshape(3,-1).T
RADIX = np.array([16,4,1])
# Columns are physical site order, rows are received slots.
LOOKUP = (STATES[:,PERMS]@RADIX).T
INVERSE = np.argsort(LOOKUP,axis=1)
ORBIT = np.sort(STATES,axis=1)@RADIX
CANDIDATES = tuple((w,t) for w in (0.,.45,.85) for t in (12.,48.,192.))


def codes(X,empty=False):
    x = np.asarray(X)
    if (x.ndim!=2 or x.shape[1]!=3 or (not x.size and not empty)
            or x.dtype.kind not in "iu" or (x.size and (x.min()<0 or x.max()>3))):
        raise ValueError("Expected an integer matrix with 3 columns and symbols 0..3")
    return x.astype(int)@RADIX


def histogram(X):
    z = codes(X)
    return np.bincount(z,minlength=64)/len(z)


def frequencies(X,y,subjects):
    z = codes(X)
    labels = np.asarray(y)
    group = np.asarray(subjects)
    if (group.shape!=z.shape or labels.shape!=z.shape or
            group.dtype.kind not in "iu" or labels.dtype.kind not in "iu" or
            labels.min()<0):
        raise ValueError("Expected integer targets and subject IDs matching packets")
    classes,b = np.unique(labels,return_inverse=True)
    ids,a = np.unique(group,return_inverse=True)
    if len(ids)<2 or len(classes)<2:
        raise ValueError("Need at least two people and two classes")
    counts = np.zeros((len(ids),64,len(classes)),dtype=np.int64)
    np.add.at(counts,(a,z,b),1)
    return counts,classes,ids


def atoms(counts,mix):
    n = counts.sum((1,2),keepdims=True)
    if (n<=0).any():
        raise ValueError("Empty profile")
    p = counts/n
    pool = p.mean(0,keepdims=True)
    # A small independent component covers unobserved symbol triples.
    base = pool.sum(1,keepdims=True)/64.
    if not mix:
        p = pool
    return (.995*((1.-mix)*pool+mix*p)+.005*base)


def posterior(atlas,context,temperature):
    """Vectorized Hellinger weights over all subject profiles and assignments."""
    if context is None:
        return np.full((len(atlas),6),1/(6*len(atlas)))
    mass = atlas.sum(-1)
    affinity = np.sqrt(mass)@np.sqrt(context[INVERSE]).T
    values = np.exp(temperature*(affinity-affinity.max()))
    return values/values.sum()


def decision_table(atlas,weights):
    """Marginalize the *joint* evidence including current packet likelihood."""
    aligned = np.einsum("sp,sxy->pxy",weights,atlas)
    # For hypothesis p the received packet has canonical code LOOKUP[p,x].
    joint = aligned[np.arange(6)[:,None],LOOKUP].sum(0)
    return joint/joint.sum(1,keepdims=True)


def choose(counts):
    """Cross-validate transfer to subjects without reading a target class at inference."""
    if len(counts)<3:
        raise ValueError("Automatic selection requires three training people")
    results = []
    for i,test in enumerate(counts):
        fit = np.delete(counts,i,axis=0)
        q = test.sum(1)
        if q.sum()<2:
            raise ValueError("Need at least two packets per selection group")
        # Score one query with its own code removed from the empirical context.
        valid = np.flatnonzero(q)
        context = (q-np.eye(64)[valid])/(q.sum()-1)
        scores = []
        for mix in sorted(set(m for m,t in CANDIDATES)):
            atlas = atoms(fit,mix)
            affinity = np.sqrt(atlas.sum(-1))@np.sqrt(context[:,INVERSE]).transpose(0,2,1)
            aligned = atlas[:,LOOKUP[:,valid],:].transpose(2,0,1,3)
            for w,t in CANDIDATES:
                if w!=mix:
                    continue
                amount = np.exp(t*(affinity-affinity.max((1,2),keepdims=True)))
                pred = np.einsum("xsp,xspc->xc",amount,aligned).argmax(-1)
                scores.append(test[valid,pred].sum()/test.sum())
        results.append(scores)
    means = np.mean(results,axis=0)
    return int(np.argmax(means)),means


class RosterClassifier(BaseEstimator):
    """Fit on canonical packets. Test history and queries must share the same slots.

    Each sensor transmits a single symbol in {0,1,2,3}. The same encoder is
    applied at every site. No history labels, timestamps or site IDs are used.
    The history is separate from the query. If it is absent, use uniform weights.
    """

    def __init__(self, *, mix=None, temperature=None):
        self.mix = mix
        self.temperature = temperature

    def fit(self,X,y,*,subjects):
        counts,classes,ids = frequencies(X,y,subjects)
        if self.mix is None and self.temperature is None:
            i,cv = choose(counts)
            mix,temp = CANDIDATES[i]
        else:
            mix,temp = self.mix,self.temperature
            if (type(mix) not in (int,float) or not 0<=mix<1 or type(temp) not in
                    (int,float) or not 0<=temp<=1e6):
                raise ValueError("Supply both parameters or neither")
            cv = None
        self.mix_,self.temperature_,self.validation_accuracy_ = mix,temp,cv
        self.n_features_in_ = 3
        self.classes_ = classes
        self.n_subjects_ = len(ids)
        self.atlas_ = atoms(counts,mix)
        return self

    def distribution(self,history=None):
        check_is_fitted(self,"atlas_")
        context = None if history is None else histogram(history)
        return posterior(self.atlas_,context,self.temperature_)

    def table(self,history=None):
        return decision_table(self.atlas_,self.distribution(history))

    def predict_proba(self,X,*,history=None):
        return self.table(history)[codes(X)]

    def predict(self,X,*,history=None):
        probabilities = self.predict_proba(X,history=history)
        return self.classes_[probabilities.round(13).argmax(1)]
