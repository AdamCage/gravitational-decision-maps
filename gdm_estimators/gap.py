"""Learn a two-regime top-two rule and its distinguishing interval from calibration."""
from dataclasses import dataclass

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted


def _scores(x, d=None):
    a = np.asarray(x)
    if (a.ndim!=2 or not a.size or a.shape[1]<2 or (d is not None and a.shape[1]!=d)
            or a.dtype.kind not in "iuf" or not np.isfinite(a).all()):
        raise ValueError("Expected finite scores with two or more columns")
    a = np.ascontiguousarray(a,dtype=np.float64)
    if not np.isfinite(a).all() or abs(a).max()>1e100:
        raise ValueError("Out of range")
    return a


def _top(x):
    first = x.argmax(1)
    rows = np.arange(len(x))
    tmp = x.copy()
    tmp[rows,first] = -np.inf
    second = tmp.argmax(1)
    return (x[rows,first]-x[rows,second])*.5,first,second


def _threshold(gap, gain):
    """Minimize empirical 0/1 risk. Ties prefer less intervention."""
    order = np.argsort(gap,kind="stable")
    values = gap[order]
    ends = np.flatnonzero(np.r_[values[1:]!=values[:-1],True])
    counts = np.cumsum(gain[order],dtype=np.int64)[ends]
    j = counts.argmax()
    return float(values[ends[j]]) if counts[j]>0 else -np.inf


def _separator(x,y):
    """Maximal empirical probability contrast over half-open intervals."""
    v = np.unique(np.concatenate([x,y]))
    fx = np.r_[0,np.searchsorted(np.sort(x),v,side="right")]
    fy = np.r_[0,np.searchsorted(np.sort(y),v,side="right")]
    diff = fx*len(y)-fy*len(x)
    left,right = sorted((int(diff.argmin()),int(diff.argmax())))
    bounds = np.r_[-np.inf,v]
    mass = np.array([(fx[right]-fx[left])/len(x),(fy[right]-fy[left])/len(y)])
    return (float(bounds[left]),float(bounds[right])),mass


@dataclass(frozen=True)
class GapDecision:
    labels: np.ndarray
    regime: np.ndarray
    switched: np.ndarray
    fraction: np.ndarray


class IntervalGapClassifier(BaseEstimator):
    """Fit on two calibration domains. Predict one unlabelled window at a time.

    X contains observed scores, y contains integer reference classes, and regime
    contains 0 or 1 for calibration only. predict(X) returns a vector of classes.
    With a single query or no empirical contrast, use the pooled empirical rule.
    This is a transductive classifier: concatenating windows changes the problem.
    """
    def fit(self,X,y,*,regime):
        x = _scores(X)
        s = np.asarray(regime)
        y = np.asarray(y)
        if (s.shape!=(len(x),) or s.dtype.kind not in "iu" or
                not np.array_equal(np.unique(s),[0,1])):
            raise ValueError("Need both calibration regimes 0 and 1")
        if (y.shape!=(len(x),) or y.dtype.kind not in "iu" or y.min()<0 or y.max()>=x.shape[1]):
            raise ValueError("Expected one integer class index per row")
        g,top,second = _top(x)
        gain = (y==second).astype(np.int64)-(y==top)
        groups = [s==j for j in (0,1)]
        self.thresholds_ = np.array([_threshold(g[m],gain[m]) for m in groups])
        self.pooled_ = _threshold(g,gain)
        self.interval_,self.fractions_ = _separator(*(g[m] for m in groups))
        self.calibration_counts_ = np.bincount(s.astype(int),minlength=2)
        self.n_features_in_ = x.shape[1]
        self.classes_ = np.arange(x.shape[1])
        return self

    def decide(self,X):
        """Use regime -1 for fallback. The selected regime omits its own row."""
        check_is_fitted(self,"interval_")
        g,top,second = _top(_scores(X,self.n_features_in_))
        n = len(g)
        inside = ((g>self.interval_[0])&(g<=self.interval_[1])).astype(np.int64)
        if n==1 or self.fractions_[0]==self.fractions_[1]:
            s = np.full(n,-1,dtype=int)
            fraction = np.full(n,np.nan)
            tau = self.pooled_
        else:
            fraction = (inside.sum()-inside)/(n-1)
            s = abs(fraction[:,None]-self.fractions_).argmin(1)
            tau = self.thresholds_[s]
        flip = g<=tau
        return GapDecision(np.where(flip,second,top),s,flip,fraction)

    def predict(self,X):
        return self.decide(X).labels

    def predict_pooled(self,X):
        check_is_fitted(self,"pooled_")
        g,top,second = _top(_scores(X,self.n_features_in_))
        return np.where(g<=self.pooled_,second,top)
