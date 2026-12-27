"""Multiple error recovery with a learned sparse response dictionary and shared trees."""
from dataclasses import dataclass
import pickle

import numpy as np
from scipy.special import softmax
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.utils.validation import check_is_fitted
from threadpoolctl import threadpool_limits


def _matrix(x, d=None):
    a = np.asarray(x)
    if (a.ndim!=2 or a.dtype.kind not in "iuf" or min(a.shape)<1 or a.shape[1]<3
            or (d is not None and d!=a.shape[1]) or not np.isfinite(a).all()
            or np.max(np.abs(a.astype(float)))>1e12):
        raise ValueError("Expected finite aligned scores of magnitude at most 1e12")
    return np.ascontiguousarray(a,dtype=np.float64)


def _pair(x,z,d=None):
    x = _matrix(x,d)
    z = _matrix(z,x.shape[1])
    if (x.shape!=z.shape or np.max(abs(z.mean(1)))>1e-5 or
            np.max(abs((z*z).mean(1)-1))>1e-5):
        raise ValueError("Expected one standardized target per observation")
    return x,z


def _response(error):
    """Estimate recurring side responses by a robust signed ratio, with an axis fallback."""
    d = error.shape[1]
    bank = np.eye(d)
    cut = np.maximum(.25,.55*np.max(abs(error),axis=1))
    for j in range(d):
        rows = abs(error[:,j])>cut
        if rows.sum()<5:
            continue
        ratios = error[rows]/error[rows,j,None]
        ratios[:,j] = 0.
        med = np.median(ratios,axis=0)
        stable = np.mean(abs(ratios-med)<.04+.15*abs(med),axis=0)
        side = np.where((stable>=.60)&(abs(med)>.055),med,0.)
        # Keep a strictly dominant diagonal even under spurious common-mode shifts.
        if abs(side).sum()<=.80:
            bank[j] += side
    return bank


@dataclass
class _Context:
    bank: np.ndarray
    prototypes: np.ndarray
    center: np.ndarray
    weights: np.ndarray


def _context(x,z,profiles=True):
    d = z.shape[1]
    bank = _response(x-z) if profiles else np.eye(d)
    # Predict a clean coordinate from the other coordinates, with ridge shrinkage.
    center = z.mean(0)
    precision = np.linalg.inv(np.cov(z.T,bias=True)+.25*np.eye(d))
    weights = -precision/precision.diagonal()
    np.fill_diagonal(weights,0.)
    # Class-conditional average given the CLEAN head decision, never the object label.
    winner = z.argmax(1)
    count = np.bincount(winner,minlength=d)
    proto = np.zeros((d,d))
    np.add.at(proto,winner,z)
    prior = np.full((d,d),-z.max(1).mean()/(d-1))
    np.fill_diagonal(prior,z.max(1).mean())
    proto = (proto+3*prior)/(count+3)[:,None]
    return _Context(bank,proto,center,weights)


def _other(x):
    top = np.partition(x,-2,axis=1)[:,-2:]
    return np.where(x==top[:,1:],top[:,:1],top[:,1:])


def _evidence(x,ctx,*,context=True,pursuit=True):
    """Propose simultaneous impulses and reinstate each one to test its necessity."""
    d = x.shape[1]
    bound = np.sqrt(d-1)
    bad = abs(x)>bound+1e-8
    u = np.where(bad,0.,x)
    center = np.median(u,axis=1,keepdims=True)
    scale = np.maximum(.15,1.4826*np.median(abs(u-center),axis=1,keepdims=True))
    other = _other(u)
    total = u.sum(1,keepdims=True)
    energy = (u*u).sum(1,keepdims=True)-d
    single = u-total
    columns = [x, x-_other(x), (x-center)/scale, other, u-other, single,
               abs(energy-u*u+single*single), energy-u*u, total, energy,
               x.sum(1,keepdims=True), center, scale, bad.sum(1,keepdims=True)]
    bank = ctx.bank
    side = bank-np.eye(d)
    # Very large values remain visible to the trees. Bound their numerical
    # leverage in the coupled sweeps, where imperfect gains could amplify them.
    v = np.clip(x,-2*bound,2*bound)
    full_energy = (v*v).sum(1,keepdims=True)-d
    s = v.sum(1,keepdims=True)
    lengths = (bank*bank).sum(1)
    gains = bank.sum(1)
    residual = full_energy+s/gains*(s/gains*lengths-2*(v@bank.T))
    columns.extend([v@side.T,(v@side.T)-v*(lengths-1),
                    abs(residual), np.min(abs(residual),axis=1,keepdims=True)])
    # Iterative hard thresholding in the peak-normalized basis.
    cut = np.clip(3.*scale,1.55,2.50)
    a = np.zeros_like(v)
    for _ in range(3):
        innovation = v - a@side - center
        a = np.where(abs(innovation)>cut,innovation,0.)
    clean = v - a@bank
    reinstated = clean+a
    increase = a*(2*(clean@bank.T)+a*lengths)
    excess = (clean*clean).sum(1,keepdims=True)-d
    hypothetical = excess+increase
    hypothetical_sum = clean.sum(1,keepdims=True)+a*gains
    columns.extend([reinstated,a,clean,clean@side.T,
                    (a!=0).sum(1,keepdims=True),excess,hypothetical,abs(hypothetical),
                    hypothetical_sum,abs(hypothetical_sum),increase,
                    abs(hypothetical)-np.min(abs(hypothetical),axis=1,keepdims=True)])
    if not pursuit:
        # Matched context control. Remove every feature derived from the pursuit.
        columns = columns[:14]
        reinstated = u
    if context:
        templates = ctx.prototypes.copy()
        np.fill_diagonal(templates,0.)
        contexts = (u,clean) if pursuit else (u,)
        for t in contexts:
            t = np.clip(t,-2.,2.)
            guess = (t-ctx.center)@ctx.weights+ctx.center
            evidence = t@templates.T
            columns.extend([guess,reinstated-guess,evidence,evidence-_other(evidence)])
    f = np.empty(x.shape+(len(columns),),dtype=np.float32)
    for j,value in enumerate(columns):
        f[:,:,j] = value
    return f.reshape(x.size,-1)


def _clean(x):
    """Tolerances enclose rounding of normal-sized standardized rows through float16."""
    d = x.shape[1]
    return (abs(x.sum(1))<=.00051*d)&(abs((x*x).sum(1)-d)<=.00102*d)


def _project(mean, winners):
    """Euclidean projection onto a required winner with a tiny strict margin."""
    n,d = mean.shape
    rows = np.arange(n)
    other = mean.copy()
    other[rows,winners] = -np.inf
    eps = 1e-8
    ordered = np.sort(other,axis=1)[:,::-1][:,:-1]+eps
    origin = mean[rows,winners]
    values = (origin[:,None]+np.cumsum(ordered,axis=1))/np.arange(2,d+1)
    peak = np.maximum(origin,values.max(1))
    out = np.minimum(mean,peak[:,None]-eps)
    out[rows,winners] = peak
    return out


def _apply(x,mean,proto,blend,margin,guard=True):
    rank = (1.-blend)*mean+blend*proto
    restored = _project(mean,rank.argmax(1))
    top = np.partition(rank,-2,axis=1)[:,-2:]
    low = (top[:,1]-top[:,0]<margin)&(abs(x).max(1)<=np.sqrt(x.shape[1]-1)+1e-8)
    abstain = (_clean(x)|low) if guard else np.zeros(len(x),dtype=bool)
    return np.where(abstain[:,None],x,restored),abstain


class AdaptiveScoreRepair(TransformerMixin,BaseEstimator):
    """Estimate multiple errors from pairs, without needing their number or positions.

    X denotes received scores and y their standardized clean counterparts, not
    class labels. Supply a separate validation pair or reserve the final fifth.
    A skipped correction returns its input. Predictions always use the restored
    vector. The profiles and context switches support controlled ablations.
    """
    def __init__(self, *, profiles=True, context=True, pursuit=True, random_state=932113):
        self.pursuit = pursuit
        self.profiles = profiles
        self.context = context
        self.random_state = random_state

    def _features(self,x,ctx):
        return _evidence(x,ctx,context=self.context,pursuit=self.pursuit)

    def fit(self,X,y,*,validation=None):
        x,z = _pair(X,y)
        d = x.shape[1]
        if validation is None:
            n = len(x)*4//5
            xv,zv = x[n:],z[n:]
            x,z = x[:n],z[:n]
        else:
            xv,zv = _pair(*validation,d=d)
        if len(x)<32 or not len(xv):
            raise ValueError("Require at least 32 training pairs and one validation pair")
        if not all(isinstance(a,bool) for a in (self.profiles,self.context,self.pursuit)):
            raise ValueError("profiles, pursuit and context must be boolean")
        if type(self.random_state) is not int or not 0<=self.random_state<2**32:
            raise ValueError("Expected an integer random state in [0,2**32)")
        with threadpool_limits(limits=1):
            # Cross-fit all quantities derived from residuals and clean heads.
            data = []
            for fold in np.array_split(np.arange(len(x)),4):
                keep = np.ones(len(x),bool)
                keep[fold] = False
                ctx = _context(x[keep],z[keep],self.profiles and self.pursuit)
                data.append(self._features(x[fold],ctx))
            features = np.concatenate(data)
            self.context_ = _context(x,z,self.profiles and self.pursuit)
            self.n_features_in_ = d
            self.n_pairs_ = len(x)
            self.n_validation_ = len(xv)
            self.n_coupled_ = int(np.sum(np.count_nonzero(self.context_.bank,axis=1)>1))
            options = dict(max_iter=52,max_leaf_nodes=15,min_samples_leaf=20,
                           max_bins=255,learning_rate=.12,l2_regularization=1.,
                           random_state=self.random_state,early_stopping=False)
            self.regressor_ = HistGradientBoostingRegressor(**options).fit(features,z.ravel())
            winner = z.argmax(1)[:,None]==np.arange(d)
            self.ranker_ = HistGradientBoostingClassifier(**options).fit(features,winner.ravel())
            u,p = self._components(xv)
            target = zv.argmax(1)
            candidates = []
            for blend in (0.,.10,.25,.50,.75,1.):
                for margin in (0.,.10,.25,.50):
                    result,_ = _apply(xv,u,p,blend,margin)
                    hits = int((result.argmax(1)==target).sum())
                    candidates.append((hits,-float(np.mean((result-zv)**2)),-blend,-margin))
            self.validation_hits_,_,b,m = max(candidates)
            self.blend_,self.margin_ = -b,-m
        return self

    @property
    def parameter_bytes_(self):
        check_is_fitted(self,"blend_")
        return len(pickle.dumps(self,protocol=5))

    def _components(self,x):
        f = self._features(x,self.context_)
        mean = self.regressor_.predict(f).reshape(x.shape)
        odds = self.ranker_.decision_function(f).reshape(x.shape)
        return mean,softmax(odds,axis=1)@self.context_.prototypes

    def restore(self,X,*,guard=True):
        """Return the restored scores and a boolean mask of unchanged rows by policy."""
        check_is_fitted(self,"blend_")
        x = _matrix(X,self.n_features_in_)
        values,flags = [],[]
        with threadpool_limits(limits=1):
            for start in range(0,len(x),512):
                q = x[start:start+512]
                u,p = self._components(q)
                r,f = _apply(q,u,p,self.blend_,self.margin_,guard)
                values.append(r)
                flags.append(f)
        return np.concatenate(values),np.concatenate(flags)

    def transform(self,X):
        return self.restore(X)[0]

    def predict(self,X):
        return self.transform(X).argmax(1)
