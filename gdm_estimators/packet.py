"""A common local quantizer selected by cross-person anonymous-packet prediction."""
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.validation import check_is_fitted
from .roster import LOOKUP, INVERSE, RADIX, RosterClassifier


def features(signals):
    """Input [sites, records, samples, 3]. Output [records, sites, features]."""
    signals = np.asarray(signals,dtype=np.float64)
    if (signals.ndim!=4 or signals.shape[3]!=3 or signals.shape[2]<8 or
            not signals.size or not np.isfinite(signals).all() or abs(signals).max()>1e6):
        raise ValueError("Expected finite triaxial accelerometer recordings")
    values = []
    for x in signals:
        cen = x-x.mean(1,keepdims=True)
        mag = np.linalg.norm(x,axis=2)
        rms = np.sqrt((cen*cen).sum(2).mean(1))
        step = np.sqrt((np.diff(x,axis=1)**2).sum(2).mean(1))
        fft = np.abs(np.fft.rfft(cen,axis=1))**2
        power = fft[:,1:].sum(2)
        dom = power.argmax(1)
        frac = power/(power.sum(1,keepdims=True)+1e-12)
        gram = np.linalg.eigvalsh(cen.transpose(0,2,1)@cen)/x.shape[1]
        f = np.column_stack((rms,step,mag.std(1),dom,mag.mean(1),mag.max(1),mag.min(1),
                             step/(rms+1e-6),frac.max(1),frac[:,:5].sum(1),
                             gram,gram[:,-1]/(gram.sum(1)+1e-10),
                             x.mean(1),x.std(1),x.max(1),x.min(1)))
        values.append(f)
    return np.stack(values,axis=1)



def _score(hist,aligned=False,unordered=False):
    """Mean held-profile Brier skill plus accuracy. This is a training objective."""
    k = len(hist)
    empirical = hist/hist.sum((1,2),keepdims=True)
    other = (empirical.sum(0,keepdims=True)-empirical)/(k-1)
    other = .995*other+.005*other.sum(1,keepdims=True)/64
    if aligned:
        score = other
    elif unordered:
        score = other[:,LOOKUP,:].mean(1)
    else:
        # Estimated channel probabilities under each hypothesis p.
        ref = np.sqrt(other.sum(-1))
        obs = np.sqrt(empirical.sum(-1))
        sim = np.einsum("uz,upz->up",ref,obs[:,INVERSE])
        weights = np.exp(48.*(sim-sim.max(1,keepdims=True)))
        score = np.einsum("up,upzc->uzc",weights,other[:,LOOKUP,:])
    # Some inner fits can lack an entire label. Every code has positive total mass.
    pred = score.argmax(-1)
    acc = np.take_along_axis(empirical,pred[...,None],axis=-1).sum()/k
    p = score/score.sum(-1,keepdims=True)
    quality = (2*np.sum(empirical*p)-np.sum(empirical.sum(-1)*(p*p).sum(-1)))/k
    return .4*acc+.6*quality


class PacketEncoder(BaseEstimator):
    """Partition local features, then jointly recode the leaves using simultaneous triples.

    All placements use exactly the same tree and map. No other site's value or
    placement information is required when the local device encodes an observation.
    """
    def __init__(self, *, leaves=24, starts=4, passes=4, aligned=False, unordered=False,
                 random_state=8492):
        self.leaves = leaves
        self.starts = starts
        self.passes = passes
        self.aligned = aligned
        self.unordered = unordered
        self.random_state = random_state

    def fit(self,X,y,*,subjects):
        if self.aligned and self.unordered:
            raise ValueError("Choose at most one control objective")
        x = np.asarray(X,dtype=float)
        label = np.asarray(y)
        group = np.asarray(subjects)
        if (x.ndim!=3 or x.shape[1]!=3 or not x.size or not np.isfinite(x).all()
                or label.shape!=group.shape or label.shape!=(len(x),)
                or label.dtype.kind not in "iu" or group.dtype.kind not in "iu"):
            raise ValueError("Supply finite [record,3,feature] data and integer labels, subjects")
        for value in (self.leaves,self.starts,self.passes):
            if type(value) is not int or value<1:
                raise ValueError("Expected positive search sizes")
        classes,t = np.unique(label,return_inverse=True)
        people,u = np.unique(group,return_inverse=True)
        if min(len(people),len(classes))<2 or self.leaves<4:
            raise ValueError("At least two people, two classes and four leaves are required")
        d = len(classes)
        tree = DecisionTreeClassifier(criterion="entropy",max_leaf_nodes=self.leaves,
                min_samples_leaf=.005,random_state=self.random_state)
        flat = x.reshape(-1,x.shape[-1])
        tree.fit(flat,t.repeat(3))
        ids,leaf = np.unique(tree.apply(flat),return_inverse=True)
        leaf = leaf.reshape(-1,3)
        def objective(a):
            code = a[leaf]@RADIX
            idx = (u*64+code)*d+t
            h = np.bincount(idx,minlength=len(people)*64*d).reshape(len(people),64,d)
            return _score(h,self.aligned,self.unordered)
        rng = np.random.default_rng(self.random_state)
        best = -np.inf
        for start in range(self.starts):
            a = rng.permutation(len(ids))%4
            quality = objective(a)
            for _ in range(self.passes):
                old = quality
                for j in rng.permutation(len(ids)):
                    chosen = a[j]
                    for symbol in range(4):
                        if symbol==a[j]:
                            continue
                        proposal = a.copy()
                        proposal[j] = symbol
                        value = objective(proposal)
                        if value>quality+1e-12:
                            chosen,quality = symbol,value
                    a[j] = chosen
                if quality==old:
                    break
            if quality>best:
                best = quality
                self.symbols_ = a.copy()
        self.training_objective_ = best
        self.leaf_ids_,self.tree_ = ids,tree
        self.n_features_in_ = x.shape[2]
        return self

    def transform(self,X):
        """One site [n,f] or all sites [n,3,f]."""
        check_is_fitted(self,"tree_")
        a = np.asarray(X,dtype=float)
        if (a.ndim not in (2,3) or (a.ndim==3 and a.shape[1]!=3)
                or a.shape[-1]!=self.n_features_in_ or not a.size or not np.isfinite(a).all()):
            raise ValueError("Unexpected local measurements")
        b = self.tree_.apply(a.reshape(-1,self.n_features_in_))
        return self.symbols_[np.searchsorted(self.leaf_ids_,b)].reshape(a.shape[:-1])

    def receiver(self,X,y,*,subjects):
        """Fit a receiver on clean training packets encoded by this tree."""
        return RosterClassifier().fit(self.transform(X),y,subjects=subjects)
