"""Calibrated blockwise change detection and routing of standardized score vectors."""
from dataclasses import dataclass
import pickle

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted
from threadpoolctl import threadpool_limits

from .adaptive import AdaptiveScoreRepair, _matrix, _pair

MODES = ("full", "context", "raw")
BUDGETS = (1, 2, 4, 8)


@dataclass(frozen=True)
class Decision:
    """A policy decision made entirely from the current pilot transmissions."""
    mode: str
    alarm: bool
    p_value: float
    statistic: float
    component: str
    probes: int
    rms: float
    concentration: float


def _features(error, inverse):
    # The leading coordinate is identifiable by column index. A change in the
    # secondary response invalidates sparse decoding in the fitted basis.
    absolute = np.abs(error)
    magnitude = absolute.sum(axis=1)
    decoded = np.abs(error @ inverse).sum(axis=1)
    gain = (magnitude - decoded) / (.01 + magnitude)
    rms = np.sqrt(np.mean(error**2, axis=1))
    peak = np.max(absolute, axis=1)
    mean = np.mean(absolute, axis=1)
    bulk = np.median(absolute, axis=1)
    features = np.column_stack((gain, np.log(.01 + rms), np.log(.01 + bulk),
                                mean/(.01 + rms), peak/(.01 + rms),
                                error.mean(axis=1)/(.01 + rms)))
    return features, rms


def _scores(features, batch, center, scale):
    means = features.reshape(-1, batch, features.shape[1]).mean(axis=1)
    return np.abs((means - center) / scale)


def _p_value(scores, value):
    return float((1 + np.count_nonzero(scores >= value)) / (len(scores) + 1))


class ScoreChannelSwitch(BaseEstimator, TransformerMixin):
    """Choose one of two calibrated restorers or identity before receiving a block.

    fit(X, y, validation=(X_val, z_val)) requires received X and the corresponding
    standardized clean scores y. Call observe(pilot_x, pilot_z) before the payload,
    then transform(X) or predict(X). No hidden update occurs during prediction.
    One instance corresponds to one stream. reset() returns to full recovery.
    """
    names = ("sparsity_gain", "log_rms", "log_median", "concentration", "peak", "bias")

    def __init__(self, *, alpha=.05, random_state=0):
        self.alpha = alpha
        self.random_state = random_state

    def fit(self, X, y, *, validation=None):
        x, z = _pair(X, y)
        if validation is None:
            n = len(x)*4//5
            xv, zv = x[n:], z[n:]
            x, z = x[:n], z[:n]
        else:
            xv, zv = _pair(*validation, d=x.shape[1])
        if len(x) < 32 or len(xv) < 8:
            raise ValueError("Need at least 32 fit and 8 validation pairs")
        if isinstance(self.alpha, (bool, np.bool_)) or not isinstance(self.alpha, (float, int)) or not 0 < self.alpha < 1:
            raise ValueError("Expected 0 < alpha < 1")
        with threadpool_limits(limits=1):
            full = AdaptiveScoreRepair(random_state=self.random_state).fit(x, z, validation=(xv, zv))
            context = AdaptiveScoreRepair(random_state=self.random_state, pursuit=False).fit(
                x, z, validation=(xv, zv))
            inv = np.linalg.inv(full.context_.bank)
            train, _ = _features(x-z, inv)
            val, _ = _features(xv-zv, inv)
            center = train.mean(0)
            scale = np.maximum(train.std(0), .025)
            reference = {}
            for n in BUDGETS:
                scores = _scores(val[:len(val)//n*n], n, center, scale)
                reference[n] = np.column_stack((scores.max(1), scores[:, 1]))
        self.full_, self.context_ = full, context
        self.inverse_, self.center_, self.scale_, self.reference_ = inv, center, scale, reference
        self.n_features_in_ = x.shape[1]
        return self.reset()

    def reset(self):
        check_is_fitted(self, "reference_")
        self.mode_ = "full"
        self.last_decision_ = None
        self.windows_ = 0
        self.switches_ = 0
        return self

    def _inspect(self, pilot_x, pilot_z, energy_only):
        check_is_fitted(self, "reference_")
        x, z = _pair(pilot_x, pilot_z, d=self.n_features_in_)
        n = len(x)
        if n not in BUDGETS:
            raise ValueError("Use 1, 2, 4 or 8 probes")
        features, rms = _features(x-z, self.inverse_)
        scores = _scores(features, n, self.center_, self.scale_)[0]
        j = 1 if energy_only else int(scores.argmax())
        stat = float(scores[j])
        p = _p_value(self.reference_[n][:, int(energy_only)], stat)
        alarm = bool(p <= self.alpha)
        level = float(np.median(rms))
        concentration = float(np.median(features[:, 3]))
        # Dense near-isotropic noise has mean |e| / RMS close to sqrt(2/pi).
        # Preserve these vectors and weak signals. A sparse mismatch warrants
        # a model that does not use the now unreliable side responses.
        mode = "full"
        if alarm:
            mode = "raw" if level < .12 or concentration >= .68 else "context"
        return Decision(mode, alarm, p, stat, self.names[j], n, level, concentration)

    def inspect(self, pilot_x, pilot_z, *, energy_only=False):
        """Stateless inspection. energy_only is a matched detector ablation."""
        return self._inspect(pilot_x, pilot_z, energy_only)

    def observe(self, pilot_x, pilot_z):
        decision = self.inspect(pilot_x, pilot_z)
        self.switches_ += int(decision.mode != self.mode_)
        self.windows_ += 1
        self.mode_ = decision.mode
        self.last_decision_ = decision
        return decision

    def transform(self, X):
        check_is_fitted(self, "reference_")
        if self.mode_ == "raw":
            return _matrix(X, self.n_features_in_).copy()
        return (self.full_ if self.mode_ == "full" else self.context_).transform(X)

    def predict(self, X):
        return self.transform(X).argmax(axis=1)

    @property
    def parameter_bytes_(self):
        check_is_fitted(self, "reference_")
        return len(pickle.dumps(self, protocol=5))
