"""Three fixed probe-free controls trained on the archived K49 development windows."""

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from drift_study import experiment as old
from gdm_estimators import utility as u
from . import training as t


MIN_LEAF = 12
SEED = 1043921


@dataclass(frozen=True)
class _Stump:
    feature: int | None
    threshold: float | None
    left: int
    right: int
    left_rows: int
    right_rows: int
    sum_gain: float

    def predict(self, x):
        if self.feature is None:
            return np.full(len(x), self.left, dtype=np.uint8)
        return np.where(x[:, self.feature] <= self.threshold, self.left, self.right).astype(np.uint8)


@dataclass(frozen=True)
class _Controls:
    ridge: object
    direct: ExtraTreesClassifier
    split: _Stump


def _best_split(x, g):
    """Maximize summed development gain with one split or a constant action.

    Ties favour a constant, then the smaller feature index, then the lower
    threshold. Within each leaf np.argmax favours full, context, raw in order.
    Gains are exact multiples of 1/64 for these windows.
    """
    total = g.sum(0)
    action = int(total.argmax())
    best = _Stump(None, None, action, action, len(x), 0, float(total[action]))
    candidates = np.arange(MIN_LEAF, len(x)-MIN_LEAF+1)
    for j in range(x.shape[1]):
        order = np.argsort(x[:, j], kind="stable")
        values = x[order, j]
        cuts = candidates[values[candidates-1] < values[candidates]]
        if not len(cuts):
            continue
        left = np.cumsum(g[order], axis=0)[cuts-1]
        right = total-left
        gain = left.max(1)+right.max(1)
        k = int(gain.argmax())
        if gain[k] <= best.sum_gain:
            continue
        n = int(cuts[k])
        low, high = float(values[n-1]), float(values[n])
        threshold = low+.5*(high-low)
        # With adjacent floats the midpoint can round to the upper endpoint.
        if threshold >= high:
            threshold = low
        best = _Stump(j, threshold, int(left[k].argmax()), int(right[k].argmax()),
                      n, len(x)-n, float(gain[k]))
    return best


def fit():
    """Train from old.read(t.TRAIN, 'k49_sim') alone, without query or paid features."""
    a, _ = old.read(t.TRAIN, "k49_sim")
    free, pred, labels = a["free"], a["pred"], a["labels"]
    if (free.ndim < 2 or free.shape[-1] != 10 or not free.size
            or pred.shape != free.shape[:-1]+(3, 64) or labels.shape != free.shape[:-1]+(64,)):
        raise ValueError("Expected aligned development windows with ten free features and 64 examples")
    x = u._array(free.reshape(-1, 10), (labels.size//64, 10))
    g = u.paired_gains(pred.reshape(-1, 3, 64), labels.reshape(-1, 64))
    with threadpool_limits(limits=1):
        ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.)).fit(x, g)
        direct = ExtraTreesClassifier(
            n_estimators=64, max_depth=5, min_samples_leaf=MIN_LEAF,
            max_features=1., random_state=SEED, n_jobs=1,
        ).fit(x, g.argmax(1))
        return _Controls(ridge, direct, _best_split(x, g))


def predict(model, free):
    """Return one uint8 mode per window for ridge, direct and stump in that order.

    Ridge maximizes the predicted gain relative to full. Direct classifies the
    development winner. Ties in either case use the smaller action index.
    """
    x = u._array(free, (16, 10))
    with threadpool_limits(limits=1):
        ridge = model.ridge.predict(x).argmax(1).astype(np.uint8)
        direct = model.direct.predict(x).astype(np.uint8)
    return dict(ridge=ridge, direct=direct, stump=model.split.predict(x))


def stump(model):
    """JSON-ready rule. Left means <= threshold. Features and modes are zero-based.

    For a constant, feature and threshold are null and all rows count as left.
    sum_gain sums the per-window training accuracy gains relative to full.
    """
    s = model.split
    return dict(feature=s.feature, threshold=s.threshold, left=s.left, right=s.right,
                left_rows=s.left_rows, right_rows=s.right_rows, sum_gain=s.sum_gain)
