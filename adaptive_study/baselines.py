"""Coordinate-shared baselines trained on paired scores and teacher decisions.

The two boosted models use every training row, with fixed hyperparameters and
no row-level validation split inside sklearn. Neither model uses class IDs as
features. The MAD rule uses validation teacher agreement to select its radius.
"""
from dataclasses import dataclass
import pickle

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from paired_study.controls import Entry, LIMIT


RADII = (2.5, 3., 3.5, 4., 4.5, 5., 6., 8., 12.)
TREE = dict(max_iter=40, learning_rate=.12, max_leaf_nodes=15, min_samples_leaf=20,
            l2_regularization=1., max_bins=255, early_stopping=False)


def _matrix(a, d=None):
    a = np.asarray(a)
    if (a.ndim != 2 or not a.size or a.shape[1] < 3 or a.dtype.kind not in "fiu"
            or (d is not None and a.shape[1] != d) or not np.isfinite(a).all()):
        raise ValueError("Expected finite, aligned score matrices with at least three columns")
    return np.ascontiguousarray(a, dtype=np.float64)


def _pairs(x, z, d=None):
    x = _matrix(x, d)
    z = _matrix(z, x.shape[1])
    if (x.shape != z.shape or np.max(abs(z.mean(1))) > 1e-5
            or np.max(abs((z * z).mean(1) - 1.)) > 1e-5):
        raise ValueError("Expected a standardized outgoing vector per received vector")
    return x, z


def _robust(x):
    center = np.median(x, axis=1, keepdims=True)
    scale = 1.4826 * np.median(abs(x - center), axis=1, keepdims=True)
    # Quantized or sparse scores may have zero MAD. One is the known clean RMS.
    return center, np.where(scale > 1e-12, scale, 1.)


def _invalid(x):
    return abs(x) > np.sqrt(x.shape[1] - 1) + 1e-9


@dataclass(frozen=True)
class _Reject:
    radius: float
    d: int

    def __call__(self, q):
        x = _matrix(q, self.d)
        center, scale = _robust(x)
        reject = _invalid(x) | (abs(x - center) > self.radius * scale)
        return np.where(reject, center, x)


def _other_max(x):
    # Repeated maxima remain maxima after deleting any one occurrence.
    top = np.partition(x, -2, axis=1)[:, -2:]
    return np.where(x == top[:, 1:], top[:, :1], top[:, 1:])


def _features(x):
    """One feature row per coordinate, in image-major order, without targets."""
    center, scale = _robust(x)
    bad = _invalid(x)
    u = np.where(bad, 0., x)
    other = _other_max(u)
    total = u.sum(1, keepdims=True)
    excess = (u * u).sum(1, keepdims=True) - x.shape[1]
    # If only this coordinate were corrupted, zero sum gives its required
    # replacement. Its consistency with the known energy is another feature.
    replacement = u - total
    residual = abs(excess - u * u + replacement * replacement)
    columns = (x, x - _other_max(x), (x - center) / scale, other, u - other,
               replacement, residual, excess - u * u, total, excess,
               x.sum(1, keepdims=True), center, scale, bad.sum(1, keepdims=True))
    out = np.empty(x.shape + (len(columns),), dtype=np.float64)
    for i, value in enumerate(columns):
        out[:, :, i] = value
    return out.reshape(x.size, -1)


@dataclass(frozen=True)
class _Boost:
    model: object
    d: int
    teacher: bool

    def scores(self, x, features):
        predict = self.model.decision_function if self.teacher else self.model.predict
        out = predict(features).reshape(x.shape)
        # Histogram splits can tie the best two coordinates. Break an exact
        # tie by received value, then by column index. Do not perturb near ties.
        tied = out == out.max(1, keepdims=True)
        rows = np.flatnonzero(tied.sum(1) > 1)
        if len(rows):
            col = np.where(tied[rows], x[rows], -np.inf).argmax(1)
            out[rows, col] = np.nextafter(out[rows, col], np.inf)
        return out

    def __call__(self, q):
        x = _matrix(q, self.d)
        with threadpool_limits(limits=1):
            return self.scores(x, _features(x))


def fit_controls(x, z, xv, zv, seed):
    """Return three paired_study.controls.Entry finalists, in tie-break order.

    x and xv are received scores, z and zv the corresponding clean scores.
    hist_score estimates the clean scalar by squared loss. hist_teacher ranks
    coordinates by log odds of agreeing with argmax(z). The only fitted MAD
    parameter is a float64 radius. The tree budget conservatively includes the
    entire serialized predictor, including sklearn metadata and bin thresholds.
    These byte counts exclude temporary feature matrices and inference code.
    """
    x, z = _pairs(x, z)
    d = x.shape[1]
    xv, zv = _pairs(xv, zv, d)
    if not isinstance(seed, (int, np.integer)) or isinstance(seed, bool) or not 0 <= seed < 2**32:
        raise ValueError("Expected a uint32 random seed")
    truth = zv.argmax(1)
    methods = {}

    def record(name, predictor, scores, size, config):
        if scores.shape != zv.shape or not np.isfinite(scores).all():
            raise ArithmeticError("Invalid validation scores")
        if size > LIMIT:
            raise ArithmeticError(f"{name} exceeds the 1 MiB parameter budget")
        hits = int(np.count_nonzero(scores.argmax(1) == truth))
        candidate = Entry(predictor, size, config, hits)
        if name not in methods or candidate.key > methods[name].key:
            methods[name] = candidate

    with threadpool_limits(limits=1):
        for radius in RADII:
            rule = _Reject(radius, d)
            record("mad_reject", rule, rule(xv), 8, dict(radius=radius))
        train = _features(x)
        valid = _features(xv)
        winner = z.argmax(1)[:, None] == np.arange(d)
        for name, cls, target in (
                ("hist_score", HistGradientBoostingRegressor, z),
                ("hist_teacher", HistGradientBoostingClassifier, winner)):
            model = cls(**TREE, random_state=int(seed)).fit(train, target.ravel())
            rule = _Boost(model, d, name == "hist_teacher")
            size = len(pickle.dumps(rule, protocol=5))
            config = dict(**TREE, seed=int(seed), features=train.shape[1], bytes_format="pickle5")
            record(name, rule, rule.scores(xv, valid), size, config)
    return methods
