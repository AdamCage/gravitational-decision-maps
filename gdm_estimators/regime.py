"""Learn a conservative choice of a score decoder from unlabelled payload windows.

The gate can also be fitted on an independent calibration bank with real classes.
See regime_study/THEORY.md for the precise assumptions of the risk guarantees.
"""
from dataclasses import dataclass
import pickle

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted
from threadpoolctl import threadpool_limits

from . import adaptive as ar


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _finite(a, ndim):
    a = np.asarray(a)
    _check(a.ndim == ndim and a.size and a.dtype.kind in "iuf" and
           np.isfinite(a).all(), "Expected a nonempty finite numeric array")
    return a


def _prob(v):
    _check(type(v) in (float, int) and 0 <= v <= 1, "Expected a fraction in [0,1]")


@dataclass(frozen=True)
class Route:
    """One action and its diagnostics per output row. Action zero is the default."""
    action: np.ndarray
    compatible: np.ndarray
    distance: np.ndarray
    lower_gain: np.ndarray


class WindowRiskRouter(BaseEstimator):
    """Select by worst paired gain over compatible channel signatures.

    calibration: features [modes, calibration examples, bounded coordinates],
    decisions [modes, calibration examples, actions], targets [modes, examples].
    Action zero is always available, and wins ties. The features for each row must
    be formed independently of all other query rows. Pass one window per route().
    """
    def __init__(self, *, radius=.055, padding=.01, max_distance=.35):
        self.radius = radius
        self.padding = padding
        self.max_distance = max_distance

    def fit(self, features, decisions, targets):
        for v in (self.radius, self.padding, self.max_distance):
            _prob(v)
        phi = _finite(features, 3)
        _check(phi.min() >= 0 and phi.max() <= 1, "Signatures must be bounded by [0,1]")
        pred = _finite(decisions, 3)
        y = _finite(targets, 2)
        _check(pred.shape[:2] == phi.shape[:2] == y.shape and pred.shape[-1] >= 2,
               "Incompatible decision and target dimensions")
        _check(all(a.dtype.kind in "iu" and a.min() >= 0 for a in (pred, y)),
               "Expected nonnegative integer labels")
        hits = (pred == y[..., None]).astype(float)
        self.signatures_ = np.mean(phi, axis=1, dtype=np.float64)
        self.gains_ = (hits-hits[:, :, :1]).mean(axis=1)
        self.n_calibration_ = len(phi[0])
        self.n_features_in_ = phi.shape[2]
        return self

    def _route(self, points):
        dist = np.max(np.abs(points[:, None] - self.signatures_), axis=2)
        plausible = dist <= np.minimum(dist.min(1,keepdims=True)+self.radius, self.max_distance)
        lower = np.where(plausible[..., None], self.gains_, np.inf).min(axis=1)
        lower[~plausible.any(1)] = 0.
        lower[:,1:] -= self.padding
        return Route(lower.argmax(axis=1), plausible, dist, lower)

    def route(self, features):
        """Use just the other payload rows for each decision. Never pools windows."""
        check_is_fitted(self, "gains_")
        f = _finite(features, 2).astype(float)
        _check(f.shape[1] == self.n_features_in_ and f.min() >= 0 and f.max() <= 1,
               "Unexpected signature features")
        if len(f) == 1:
            shape = (1, len(self.gains_))
            return Route(np.zeros(1, int), np.zeros(shape,bool), np.ones(shape),
                         np.zeros((1, self.gains_.shape[1])))
        # Exclusive sums avoid even a floating-point dependence on the omitted row.
        sums = np.zeros_like(f)
        sums[1:] = np.cumsum(f[:-1],axis=0)
        sums[:-1] += np.cumsum(f[:0:-1],axis=0)[::-1]
        return self._route(sums / (len(f)-1))

    def route_history(self, history):
        """Single action from a separate history for the next window."""
        check_is_fitted(self, "gains_")
        f = _finite(history, 2).astype(float)
        _check(f.shape[1] == self.n_features_in_ and f.min() >= 0 and f.max() <= 1,
               "Unexpected signature features")
        return self._route(f.mean(0,keepdims=True))


def _signature(x, inv):
    """Bounded per-frame features. No decoder or estimated regime is used."""
    d = x.shape[1]
    y = x @ inv
    top = np.partition(x,-2,axis=1)[:,-2:]
    gap = (top[:,1]-top[:,0])/2
    rms = np.sqrt(np.mean(x*x,axis=1))
    before = np.abs(x).mean(1)
    after = np.abs(y).mean(1)
    diff = (before-after) / (.01+before)
    features = [(gap>=.8)&(gap<=1.2), np.clip(.5+6*diff,0,1),
                (diff>0), np.clip((rms-1)/2,0,1),
                np.minimum(1,abs(x.sum(1))/np.sqrt(d)/2),
                np.clip((np.max(abs(x),axis=1)-np.sqrt(d-1))/3,0,1)]
    for v in (x,y):
        scale = np.sqrt(np.mean(v*v,axis=1))+.00001
        ratio = np.mean(abs(v),axis=1)/scale
        peak = np.max(abs(v),axis=1)/scale
        tail = np.sort(v*v,axis=1)[:,::-1]
        fractions = np.cumsum(tail,axis=1)/(.00001+np.sum(tail,axis=1)[:,None])
        features += [np.clip((ratio-.5)*3,0,1), (ratio>.7), (ratio>.77),
                     np.clip((peak-1.6)/2,0,1), np.minimum(1,np.median(abs(v),axis=1)/scale),
                     np.mean(abs(v)>2.0,axis=1)]
        for k in (1,2,min(4,d)):
            features.append(fractions[:,k-1])
    return np.clip(np.column_stack(features),0,1)


class DictionaryExpert(ar.AdaptiveScoreRepair):
    """Matched 38-column control. 'inverse' solves the unthresholded equation once."""
    def __init__(self, *, steps="inverse", random_state=932113):
        super().__init__(random_state=random_state)
        self.steps = steps

    def _features(self, x, ctx):
        _check(self.steps in ("inverse",1,2,3) and type(self.steps) in (str,int),
               "Expected inverse or one to three sweeps")
        # Reuse the control's 18 direct columns without changing the historical release.
        # The old code also computes three unused sweeps. Count them in timings.
        out = ar._evidence(x,ctx).reshape(*x.shape,38)
        d = x.shape[1]
        bound = np.sqrt(d-1)
        u = np.where(abs(x)>bound+1e-8,0.,x)
        v = np.clip(x,-2*bound,2*bound)
        c = np.median(u,axis=1,keepdims=True)
        cut = np.clip(3*1.4826*np.median(abs(u-c),axis=1,keepdims=True),1.55,2.50)
        B = ctx.bank
        S = B-np.eye(d)
        if self.steps=="inverse":
            w = np.linalg.solve(B.T,(v-c).T).T
            a = np.where(abs(w)>cut,w,0.)
        else:
            a = np.zeros_like(v)
            for _ in range(self.steps):
                w = v-a@S-c
                a = np.where(abs(w)>cut,w,0.)
        r = v-a@B
        alt = r+a
        change = a*(2*(r@B.T)+a*(B*B).sum(1))
        excess = (r*r).sum(1,keepdims=True)-d
        h = excess+change
        s = r.sum(1,keepdims=True)+a*B.sum(1)
        cols = [alt,a,r,r@S.T,(a!=0).sum(1,keepdims=True),excess,h,abs(h),
                s,abs(s),change,abs(h)-abs(h).min(1,keepdims=True)]
        patterns = ctx.prototypes.copy()
        np.fill_diagonal(patterns,0.)
        for t in (u,r):
            t = np.clip(t,-2.,2.)
            guess = (t-ctx.center)@ctx.weights+ctx.center
            evidence = t@patterns.T
            cols.extend([guess,alt-guess,evidence,evidence-ar._other(evidence)])
        for j,col in enumerate(cols,start=18):
            out[:,:,j] = col
        return out.reshape(x.size,38)


def _rotate(error, rng):
    """Independent rotations in blocks of at most 32. Preserves E.T @ E."""
    result = np.empty_like(error)
    order = rng.permutation(len(error))
    for k in range(0,len(order),32):
        idx = order[k:k+32]
        q, r = np.linalg.qr(rng.standard_normal((len(idx),len(idx))))
        result[idx] = (q*np.sign(np.diag(r))) @ error[idx]
    return result


def _remix(x, z, inv, seed):
    """Construct virtual domains from observed paired residuals, never true wiring."""
    rng = np.random.default_rng(seed)
    e = x-z
    dense = _rotate(e,rng)
    dec = e@inv
    shuffled = np.take_along_axis(e,np.argsort(rng.random(e.shape),axis=1),axis=1)
    half = (e+dense)/np.sqrt(2.)
    return np.stack((x,z+dec,z+shuffled,z+dense,z+half,z+.25*e))


def _portable(scores, output_dtype):
    """Preserve float64 decision after quantization by breaking only new top ties."""
    dtype = np.dtype(output_dtype)
    _check(dtype in (np.dtype('float64'),np.dtype('float32'),np.dtype('float16')),
           "Expected float16, float32 or float64")
    if np.max(abs(scores)) > np.finfo(dtype).max:
        raise ValueError("Scores exceed output range")
    winner = scores.argmax(1)
    out = scores.astype(dtype,copy=True)
    bad = np.flatnonzero(out.argmax(1)!=winner)
    if bad.size:
        j = winner[bad]
        peak = out[bad,j]
        up = peak < np.finfo(dtype).max
        out[bad[up],j[up]] = np.nextafter(peak[up],dtype.type(np.inf))
        for i,k in zip(bad[~up],j[~up]):
            t = np.nextafter(out[i,k],dtype.type(-np.inf))
            mask = out[i]==out[i,k]
            mask[k] = False
            out[i,mask] = t
    if not np.array_equal(out.argmax(1),winner):
        raise ArithmeticError("Output format changed a decision")
    return out


class LinearExpert(BaseEstimator):
    """Linear MMSE proxy with noise shape estimated from the response dictionary."""
    def fit(self,X,y):
        x,z = ar._pair(X,y)
        _check(len(x) >= 2, "Need two pairs for a sample covariance")
        self.n_features_in_ = d = x.shape[1]
        self.center_ = z.mean(0)
        b = ar._response(x-z)
        noise = (b.T@b)*(np.mean((x-z)**2)/np.mean((b*b).sum(1)))
        signal = np.cov(z.T)
        self.weights_ = np.linalg.solve(signal+noise+.1*np.eye(d),signal)
        return self

    def transform(self,X):
        check_is_fitted(self,"weights_")
        x = ar._matrix(X,self.n_features_in_)
        score = (x-self.center_)@self.weights_ + self.center_
        return np.where(ar._clean(x)[:,None],x,score)

    def predict(self,X):
        return self.transform(X).argmax(1)


class RegimeScoreRepair(BaseEstimator):
    """One supplied window per call. Training takes standardized pairs, not classes.

    Fits three source experts and one multi-domain expert, then uses a held-out
    bank to learn their paired gains in each virtual regime. Input order is
    never used as a regime label. A single query falls back to raw scores.
    """
    names = ("raw","inverse","context","remixed","linear")

    def __init__(self, *, radius=.055, padding=.01, max_distance=.35, random_state=1729):
        self.radius = radius
        self.padding = padding
        self.max_distance = max_distance
        self.random_state = random_state

    def fit(self,X,y,*,validation):
        x,z = ar._pair(X,y)
        xv,zv = ar._pair(*validation,d=x.shape[1])
        _check(len(x)>=64 and len(xv)>=16, "Need at least 64 training and 16 router pairs")
        _check(type(self.random_state) is int and 0<=self.random_state<2**32-2,
               "Expected a nonnegative integer seed below 2**32-2")
        seed = self.random_state
        with threadpool_limits(limits=1):
            # Disjoint internal tuning split. Validation remains exclusive to the router.
            n = (len(x)//5)*4
            fit = (x[:n],z[:n])
            val = (x[n:],z[n:])
            inv_model = DictionaryExpert(random_state=seed).fit(*fit,validation=val)
            context = ar.AdaptiveScoreRepair(pursuit=False,random_state=seed).fit(*fit,validation=val)
            inv = np.linalg.inv(inv_model.context_.bank)
            # Form the training remixes separately within each cross-fit fold.
            # Neither a rotation nor an estimated transform can bridge folds.
            batches = []
            for fold in np.split(np.arange(n),4):
                local = np.linalg.inv(ar._response(x[fold]-z[fold]))
                batches.append(_remix(x[fold], z[fold], local, [seed+1,int(fold[0])]))
            cal = np.concatenate(batches,axis=1)
            tune = _remix(*val,inv,seed+2)
            # All replicas of one clean row stay in a common cross-fit fold.
            def stack(a):
                return a.transpose(1,0,2).reshape(-1,a.shape[-1])
            train_z = np.repeat(fit[1],len(cal),axis=0)
            val_z = np.repeat(val[1],len(tune),axis=0)
            mixed = DictionaryExpert(random_state=seed).fit(
                stack(cal),train_z,validation=(stack(tune),val_z))
            self.experts_ = (inv_model,context,mixed,LinearExpert().fit(*fit))
            self.inverse_ = inv
            self.n_features_in_ = x.shape[1]
            self.n_pairs_ = len(x)
            examples = _remix(xv,zv,inv,seed)
            pred = self.decisions(examples.reshape(-1,x.shape[1])).reshape(
                len(examples),len(xv),len(self.names))
            f = _signature(examples.reshape(-1,x.shape[1]),inv).reshape(len(examples),len(xv),-1)
            router = WindowRiskRouter(radius=self.radius,padding=self.padding,
                                      max_distance=self.max_distance)
            self.router_ = router.fit(f,pred,np.tile(zv.argmax(1),(len(examples),1)))
        return self

    @property
    def parameter_bytes_(self):
        check_is_fitted(self,"router_")
        return len(pickle.dumps(self,protocol=5))

    def decisions(self,X):
        """All five candidate predictions, for diagnostics only."""
        check_is_fitted(self,"experts_")
        x = ar._matrix(X,self.n_features_in_)
        return np.column_stack([x.argmax(1)]+[m.predict(x) for m in self.experts_])

    def signature(self,X):
        check_is_fitted(self,"inverse_")
        x = ar._matrix(X,self.n_features_in_)
        return _signature(x,self.inverse_)

    def route(self,X):
        check_is_fitted(self,"router_")
        return self.router_.route(self.signature(X))

    def restore(self,X,*,output_dtype=np.float64):
        """One block, unmodified policy actions, and scores with a stable argmax."""
        check_is_fitted(self,"router_")
        x = ar._matrix(X,self.n_features_in_)
        route = self.route(x)
        result = x.copy()
        for j,model in enumerate(self.experts_,1):
            idx = np.flatnonzero(route.action==j)
            if idx.size:
                result[idx] = model.transform(x[idx])
        return _portable(result,output_dtype),route

    def predict(self,X):
        return self.restore(X)[0].argmax(1)
