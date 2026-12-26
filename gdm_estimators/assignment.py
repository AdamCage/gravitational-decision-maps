"""Pointwise Bayesian classification with one distinct response channel per class."""

from numbers import Real

import numpy as np
from scipy.special import log_softmax, logsumexp
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data


def _log_assignment(logits):
    """Log edge marginals of a random permutation, without enumerating permutations."""
    k = len(logits)
    # These shifts add a common constant to every permutation score.
    logits = logits - logits.max(axis=1, keepdims=True)
    logits -= logits.max(axis=0, keepdims=True)
    subsets = np.arange(1 << k)
    sizes = np.bitwise_count(subsets)
    bits = 1 << np.arange(k)
    forward = np.full(1 << k, -np.inf)
    forward[0] = 0.
    layers = []
    for row in range(k):
        ids = subsets[sizes == row + 1]
        columns = np.nonzero(ids[:, None] & bits)[1].reshape(len(ids), row + 1)
        previous = ids[:, None] ^ bits[columns]
        terms = forward[previous] + logits[row, columns]
        forward[ids] = logsumexp(terms, axis=1)
        layers.append((ids, columns, previous))

    # Propagate log probabilities backwards. Even a very unlikely training
    # assignment can have high likelihood at a new operating point.
    mass = np.full_like(forward, -np.inf)
    mass[-1] = 0.
    edges = np.full_like(logits, -np.inf)
    for row in reversed(range(k)):
        ids, columns, previous = layers[row]
        terms = forward[previous] + logits[row, columns]
        flow = mass[ids, None] + log_softmax(terms, axis=1)
        np.logaddexp.at(edges[row], columns, flow)
        np.logaddexp.at(mass, previous, flow)
    if not np.isfinite(edges).all() or any(
        np.max(np.abs(logsumexp(edges, axis=axis))) > 1e-10 for axis in (0, 1)
    ):
        raise ArithmeticError("Unreliable assignment probabilities. Check the input scales.")
    return edges


def _calibration(X, groups, k):
    if not 2 <= k <= 16 or X.shape[1] != k + 1:
        raise ValueError("Expected 2 to 16 classes and one response channel per class after load")
    if np.ptp(np.bincount(groups)) != 0:
        raise ValueError("All classes must have equal calibration counts")
    order = np.lexsort((X[:, 0], groups))
    data = X[order].reshape(k, -1, k + 1)
    t = data[0, :, 0]
    if np.any(data[:, :, 0] != t):
        raise ValueError("Every class must use the same calibration loads with the same repeats")
    if not np.any(t) or abs(t.mean()) > 1e-12 * np.max(np.abs(t)):
        raise ValueError("Calibration loads must be centered at zero with nonzero spread")
    return t, data[:, :, 1:]


class JointChannelClassifier(ClassifierMixin, BaseEstimator):
    """Infer an unknown bijection between K classes and K response channels.

    Each row contains an observed signed load followed by K responses. Training
    needs the same centered load schedule in all classes. Each new observation
    is classified independently with uniform class priors. See ASSIGNMENT.md.

    gain is the known extra slope on the assigned channel. noise_sd is the
    per-channel noise standard deviation. intercept_sd and shared_slope_sd are
    standard deviations of independent zero-mean spherical Gaussian priors.
    """

    def __init__(self, *, gain=2., noise_sd=1., intercept_sd=.45, shared_slope_sd=.8):
        self.gain = gain
        self.noise_sd = noise_sd
        self.intercept_sd = intercept_sd
        self.shared_slope_sd = shared_slope_sd

    def fit(self, X, y):
        """Learn class intercepts, common drift and assignment probabilities once."""
        self.__dict__.pop("classes_", None)
        if y is None:
            raise ValueError("Calibration requires a class label for each row")
        for name, value in self.get_params(deep=False).items():
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or not np.isfinite(float(value)) or value <= 0):
                raise ValueError(f"{name} must be a positive finite number")
        X, y = validate_data(self, X, y, dtype=np.float64)
        check_classification_targets(y)
        classes, groups = np.unique(y, return_inverse=True)
        k = len(classes)
        h, sigma, tau_a, tau_b = map(np.float64, (
            self.gain, self.noise_sd, self.intercept_sd, self.shared_slope_sd))
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
                t, z = _calibration(X, groups, k)
                info = t @ t
                v = sigma**2 / info
                slopes = np.einsum("i,cij->cj", t, z) / info
                va = 1 / (1 / tau_a**2 + len(t) / sigma**2)
                vb = 1 / (1 / tau_b**2 + k / v)
                a = z.mean(axis=1) * (len(t) * va / sigma**2)
                b = (slopes.sum(axis=0) - h) * (vb / v)
                if (not min(va, vb, v) > 0 or not np.isfinite([va, vb, v]).all()
                        or not np.isfinite(a).all() or not np.isfinite(b).all()):
                    raise FloatingPointError
                log_edges = _log_assignment((slopes - slopes.max(axis=0)) * (h / v))
        except FloatingPointError as exc:
            raise ValueError("Calibration exceeds float64 range. Rescale inputs and priors.") from exc
        self.intercept_, self.shared_slope_ = a, b
        self.intercept_variance_, self.shared_slope_variance_ = va, vb
        self.gain_, self.noise_variance_ = h, sigma**2
        self.channel_log_proba_ = log_edges
        self.classes_ = classes
        return self

    def _log_posterior(self, X):
        t = X[:, :1]
        # Divide the numerator and standard deviation by the same scale
        # before squaring. This keeps extreme extrapolation loads usable.
        scale = np.maximum(1., np.abs(t))
        u = t / scale
        sd = np.hypot(np.sqrt(self.noise_variance_ + self.intercept_variance_) / scale,
                      u * np.sqrt(self.shared_slope_variance_))
        r = (X[:, 1:] / scale - u * self.shared_slope_) / sd
        a = (self.intercept_ / scale[:, None]) / sd[:, None]
        shift = u * self.gain_ / sd
        # Drop the common -||r||^2/2 and -(t*gain)^2/(2*w) terms. Center the
        # channel evidence before adding log weights to retain small contrasts.
        base = np.einsum("nci,nci->nc", a, r[:, None] - .5 * a)
        tilt = shift * r
        tilt -= tilt.max(axis=1, keepdims=True)
        components = self.channel_log_proba_ + (tilt[:, None] - shift[:, None] * a)
        # At zero load the mixture multiplier is exactly one for every class.
        mixture = np.where(t == 0, 0., logsumexp(components, axis=2))
        return log_softmax(base + mixture, axis=1)

    def predict_log_proba(self, X):
        """Return log class probabilities with columns in classes_ order."""
        check_is_fitted(self, "classes_")
        X = validate_data(self, X, reset=False, dtype=np.float64)
        output = np.empty((len(X), len(self.classes_)))
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
                for start in range(0, len(X), 2048):
                    rows = slice(start, start + 2048)
                    output[rows] = self._log_posterior(X[rows])
                if not np.isfinite(output).all():
                    raise FloatingPointError
        except FloatingPointError as exc:
            raise ValueError("Prediction exceeds float64 range. Check units and magnitudes.") from exc
        return output

    def predict_proba(self, X):
        """Return posterior probabilities under the stated model and equal priors."""
        with np.errstate(under="ignore"):
            return np.exp(self.predict_log_proba(X))

    def predict(self, X):
        """Return the most probable original label for each observation."""
        winners = self.predict_log_proba(X).argmax(axis=1)
        return self.classes_[winners]
