"""Choose a repair and a probe budget by predicted reduction in classification loss."""
from dataclasses import dataclass
from numbers import Real
import pickle

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.utils.validation import check_is_fitted

from .adaptive import _matrix, _pair
from .switching import MODES

BUDGETS = (0, 1, 2, 4, 8)
FREE, PAID = 10, 7


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _cost(price):
    _check(isinstance(price, Real) and not isinstance(price, (bool, np.bool_)), "Invalid probe price")
    try:
        price = float(price)
    except OverflowError as exc:
        raise ValueError("Invalid probe price") from exc
    _check(np.isfinite(price) and 0 <= price <= np.finfo(float).max/8, "Invalid probe price")
    return price


def _array(x, shape):
    a = np.asarray(x)
    _check(a.shape == shape and a.dtype.kind in "fiu" and np.isfinite(a).all() and
           np.max(np.abs(a.astype(float))) <= 1e30, "Invalid training or prediction features")
    return np.asarray(a,dtype=float)


def describe(channel, received):
    """Ten free features. No pilot, clean payload or ground truth is available."""
    check_is_fitted(channel, "side_mass_")
    x = _matrix(received,channel.n_features_in_)
    rms = np.sqrt(np.mean(x*x,axis=1))
    peak = np.max(np.abs(x),axis=1)
    center = abs(x.mean(axis=1))*np.sqrt(x.shape[1])
    residual = abs(rms-1)
    decoded = np.abs(x @ channel.inverse_)
    # Large values are likelier to be impulses than the standardized class scores.
    gain = (np.abs(x)-decoded).sum(axis=1)/(.01+np.abs(x).sum(axis=1))
    return np.array([np.median(np.log(.01+center)),np.mean(np.log(.01+center)),
                     np.median(np.log(.01+residual)),np.mean(np.log(.01+residual)),
                     np.median(np.log(.01+peak)),np.median(peak/(.01+rms)),
                     np.median(np.abs(x).mean(axis=1)/(.01+rms)),
                     np.mean(gain),np.median(gain),float(channel.has_coupling_)])


def probe_features(channel, received, known):
    """Features of the exact purchased prefix. No knowledge of later transmissions."""
    x,z = _pair(received,known,channel.n_features_in_)
    d = channel.inspect(x,z)
    e = x-z
    r = np.sqrt(np.mean(e**2,axis=1))
    return np.array([np.clip(d.gain,-2,1),np.log(.01+d.rms),np.log(d.scale_ratio),
                     np.median(abs(e).mean(1)/(.01+r)),
                     np.median(abs(e).max(1)/(.01+r)),float(d.alarm),float(d.mode=="context")])


def history(channel, blocks, probe_x, probe_z):
    """Convert *past* fully logged blocks into the first three arguments of fit().

    Provide observed payloads (m,n,d) and both probe arrays (m,8,d).
    Never use this complete-feedback helper to decide which probes to buy live.
    """
    check_is_fitted(channel,"side_mass_")
    q = np.asarray(blocks)
    _check(q.ndim == 3 and min(q.shape) > 0 and q.shape[-1] == channel.n_features_in_,
           "Invalid payload blocks")
    m,n,d = q.shape
    x = _matrix(q.reshape(-1,d),d)
    px,pz = np.asarray(probe_x), np.asarray(probe_z)
    _check(px.shape == pz.shape == (m,8,d), "Expected eight recorded probes per window")
    _pair(px.reshape(-1,d),pz.reshape(-1,d),d)
    free = np.stack([describe(channel,v) for v in q])
    paid = np.array([[probe_features(channel,a[:b],z[:b]) for b in BUDGETS[1:]]
                     for a,z in zip(px,pz,strict=True)])
    pred = np.stack((channel.full_.predict(x),channel.context_.predict(x),
                     x.argmax(axis=1)),axis=0).reshape(3,m,n).transpose(1,0,2)
    return free,paid,pred


def paired_gains(predictions, labels):
    """Window-level reduction in 0-1 loss relative to full, shape (windows, 3)."""
    pred,y = np.asarray(predictions),np.asarray(labels)
    _check(y.ndim == 2 and y.size and pred.shape == (len(y),3,y.shape[1]) and
           y.dtype.kind in "iu" and pred.dtype.kind in "iu" and
           y.min()>=0 and pred.min()>=0, "Invalid development decisions")
    hits = (pred.astype(np.uint64) == y[:,None,:].astype(np.uint64)).sum(axis=2)
    return (hits-hits[:,:1])/y.shape[1]


def _forest(x,y,seed):
    return ExtraTreesRegressor(n_estimators=32,max_depth=5,min_samples_leaf=12,
                               max_features=1.,random_state=seed,n_jobs=1).fit(x,y)


def _fit_actions(x,gains,seed):
    # A separate loss model prevents large changes for raw from dominating smaller
    # differences between the two learned repairs.
    return tuple(_forest(x,gains[:,j],seed+j) for j in (1,2))


def _predict(models,x):
    return np.column_stack((np.zeros(len(x)), *(m.predict(x) for m in models)))


def _combine(free,paid,index):
    return free if not index else np.column_stack((free,paid[:,index-1]))


def select_budget(values, width, price):
    """Argmax of incremental correct answers less total charge. Ties buy less."""
    values = _array(values,(5,))
    _check(values[0]==0 and np.abs(values).max()<=1 and type(width) is int and
           0 < width <= 2**31, "Invalid relative values or window length")
    return BUDGETS[int(np.argmax(width*values - _cost(price)*np.array(BUDGETS)))]


@dataclass(frozen=True)
class RecoveryDecision:
    mode: str
    probes: int
    price: float
    # Both vectors are fractions, before multiplying by the payload length.
    budget_gains: tuple
    action_gains: tuple


class CostAwareRecovery(BaseEstimator):
    """Learn a group-cross-fitted value of information from labelled past windows.

    Supply a StructuralChannelSwitch fitted on the current calibration to recover.
    request(b) must return two NumPy matrices (received, known) of exactly b rows.
    No callbacks occur when the budget is zero. One action covers the entire block.
    """
    def __init__(self, *, random_state=1035301):
        self.random_state = random_state

    def fit(self, free, paid, predictions, labels, groups):
        """Train on complete historical feedback for all actions and probe budgets.

        free has shape (m,10), paid (m,4,7) for 1,2,4,8 probes. Predictions are
        integer arrays (m,3,n) in full, context, raw order, labels (m,n).
        Assign all versions of an example and calibration to the same group.
        """
        _check(type(self.random_state) is int and 0 <= self.random_state < 2**31, "Invalid seed")
        gains = paired_gains(predictions,labels)
        m = len(gains)
        x = _array(free,(m,FREE))
        p = _array(paid,(m,4,PAID))
        group = np.asarray(groups)
        _check(group.shape == (m,) and group.dtype.kind in "iu" and len(np.unique(group)) >= 2,
               "At least two independent integer groups required")
        # In every held-out group the budget-specific decisions exclude the group's labels.
        oof = np.empty((m,len(BUDGETS)),dtype=np.uint8)
        actions = []
        for j in range(len(BUDGETS)):
            features = _combine(x,p,j)
            for k in np.unique(group):
                hold = group==k
                _check((~hold).sum()>=24, "Insufficient windows outside a group")
                pair = _fit_actions(features[~hold],gains[~hold],self.random_state)
                oof[hold,j] = _predict(pair,features[hold]).argmax(axis=1)
            actions.append(_fit_actions(features,gains,self.random_state))
        realised = gains[np.arange(m)[:,None],oof]
        advantage = realised-realised[:,:1]
        value = _forest(x,advantage[:,1:],self.random_state+3)
        self.width_ = np.asarray(labels).shape[1]
        self.actions_, self.value_ = actions,value
        self.oof_modes_ = oof
        self.average_budget_gain_ = advantage.mean(axis=0)
        self.average_action_gain_ = gains.mean(axis=0)
        return self

    def forecast_budgets(self, free):
        """Predict gains compared with the learned zero-probe action, before requesting."""
        check_is_fitted(self,"value_")
        f = _array(free,(FREE,))
        return np.r_[0., self.value_.predict(f[None])[0]].clip(-1.,1.)

    def forecast_actions(self, free, budget, extra=None):
        """Conditional gains against always using full, after the price is sunk."""
        check_is_fitted(self,"actions_")
        _check(type(budget) is int and budget in BUDGETS, "Unknown probe count")
        f = _array(free,(FREE,))
        if budget:
            f = np.r_[f,_array(extra,(PAID,))]
        else:
            _check(extra is None,"Zero budget cannot access probe features")
        return _predict(self.actions_[BUDGETS.index(budget)],f[None])[0].clip(-1.,1.)

    def recover(self, channel, received, request=None, *, price=1.):
        """Return (restored, decision). Predict budget using only the buffered input."""
        check_is_fitted(self,"width_")
        price = _cost(price)
        x = _matrix(received,channel.n_features_in_).copy()
        _check(len(x) == self.width_, "Train the selector at the requested window length")
        f = describe(channel,x)
        values = self.forecast_budgets(f)
        b = select_budget(values,len(x),price)
        extra = None
        if b:
            _check(callable(request), "A callback is needed for paid probes")
            answer = request(b)
            _check(isinstance(answer,(tuple,list)) and len(answer)==2 and
                   all(isinstance(a,np.ndarray) and a.shape==(b,x.shape[1]) for a in answer),
                   "Expected two NumPy matrices with exactly the purchased shape")
            px,pz = answer
            extra = probe_features(channel,px,pz)
        predicted = self.forecast_actions(f,b,extra)
        mode = MODES[int(predicted.argmax())]
        result = x
        if mode != "raw":
            estimator = channel.full_ if mode=="full" else channel.context_
            result = estimator.transform(x)
        return result, RecoveryDecision(mode,b,price,tuple(map(float,values)),tuple(map(float,predicted)))

    @property
    def parameter_bytes_(self):
        check_is_fitted(self,"actions_")
        return len(pickle.dumps(self,protocol=5))
