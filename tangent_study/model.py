"""Fit solely on the observable training fragments. Queries are never pooled."""

from dataclasses import dataclass

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.svm import SVC

from .data import SPEC


FIT = SPEC["fit"]
STATIC = tuple(FIT["static_roster_in_order"])
PRIMARY = SPEC["analysis"]["primary_model"]
CONTROLS = tuple(SPEC["analysis"]["primary_controls"])
METHODS = STATIC + ("cv_champion", "center", "gated_zero", "gated_one",
                    "gated_four", "gated_exact", "gated_affine", "ungated_four")
LIMIT = FIT["max_length_parameter"]


def _dot(a, b):
    return np.einsum("...k,...k->...", a, b)


def _pca(blocks):
    centered = blocks - blocks.mean(axis=1, keepdims=True)
    cov = np.swapaxes(centered, 1, 2) @ centered / blocks.shape[1]
    d = blocks.shape[-1]
    avg = np.trace(cov, axis1=1, axis2=2)/d
    spectrum, basis = np.linalg.eigh(0.95*cov + 0.05*avg[:, None, None]*np.eye(d))
    ratio = spectrum[:, -1]/np.maximum(spectrum[:, -2], 1e-20)
    return ratio, basis[:, :, -1]


def _sine(cos):
    return np.sqrt(np.maximum(0, 1-cos**2))


def _candidates_root(a, b, c, d, limit):
    """All candidates for the box minimum when derivative is a*s³+b*s²+c*s+d.

    Split the interval at real turning points, then solve on monotone pieces.
    Endpoints include repeated roots. A zero cubic term here implies zero
    quadratic term because both come from a vanishing curvature vector.
    """
    disc = b*b - 3*a*c
    root = np.sqrt(np.maximum(0, disc))
    # Avoid cancellation for the root closest to zero.
    h = -b - np.copysign(root, b)
    valid = (a > 0) & (disc >= 0)
    r1 = np.divide(h, 3*a, out=np.zeros_like(c), where=valid)
    r2 = np.divide(c, h, out=np.zeros_like(c), where=valid & (h != 0))
    turns = np.clip(np.stack([np.minimum(r1, r2), np.maximum(r1, r2)]), -limit, limit)
    edges = np.concatenate([np.full_like(turns[:1], -limit), turns, np.full_like(turns[:1], limit)])

    def value(s):
        return ((a*s+b)*s+c)*s+d

    lo, hi = edges[:-1].copy(), edges[1:].copy()
    initial_sign = value(lo) < 0
    for _ in range(52):
        mid = (lo + hi)/2
        advance = (value(mid) < 0) == initial_sign
        lo, hi = np.where(advance, mid, lo), np.where(advance, hi, mid)
    # On a rootless piece this adds an endpoint, which cannot alter the minimum.
    return np.concatenate([edges, (lo + hi)/2])


def exact_distance(offset, v, curvature, limit=LIMIT):
    """Minimum squared distance to each bounded parabola in floating point."""
    a = 0.5*_dot(curvature, curvature)
    b = 1.5*_dot(v, curvature)
    c = _dot(v, v) - _dot(offset, curvature)
    d = -_dot(offset, v)
    best = _dot(offset, offset)
    for s in _candidates_root(a, b, c, d, limit):
        r = offset - s[..., None]*(v+0.5*s[..., None]*curvature)
        best = np.minimum(best, _dot(r, r))
    return best


@dataclass(frozen=True)
class Geometry:
    center: np.ndarray
    label: np.ndarray
    axis: np.ndarray
    tangent: np.ndarray
    curvature: np.ndarray
    ratio: np.ndarray
    worst_sine: np.ndarray
    supported: np.ndarray

    @classmethod
    def fit(cls, core):
        fragments, counts = np.unique(core.fragment, return_counts=True)
        if not len(fragments) or np.any(counts != counts[0]):
            raise ValueError("This protocol requires equal-sized nonempty fragments")
        rows = np.stack([np.flatnonzero(core.fragment == ident) for ident in fragments])
        blocks = core.x[rows]
        center = blocks.mean(axis=1)
        labels = core.y[rows]
        if np.any(labels != labels[:, :1]):
            raise ValueError("Each acquisition fragment must have a single training label")
        y = labels[:, 0]
        ratio, axis = _pca(blocks)
        group = core.group[rows]
        deleted_sines = []
        for g in np.unique(group):
            mask = group != g
            if not np.all(mask.sum(axis=1) == mask.sum(axis=1)[0]):
                raise ValueError("Deletion groups must have the same size in each fragment")
            subset = blocks[mask].reshape(len(blocks), -1, blocks.shape[-1])
            _, alt = _pca(subset)
            deleted_sines.append(_sine(_dot(axis, alt)))
        worst = np.max(deleted_sines, axis=0)
        stable = (ratio >= FIT["minimum_eigenvalue_ratio"]) & (worst <= FIT["maximum_leave_group_out_sine"])

        diff = center[None, :, :] - center[:, None, :]
        along = _dot(axis[:, None, :], diff)
        normal = diff - along[..., None]*axis[:, None, :]
        close = (np.linalg.norm(normal, axis=-1) <=
                 FIT["max_peer_normal_intercept"] + FIT["max_peer_normal_slope"]*np.abs(along))
        peer = ((y[:, None] == y[None, :]) & stable[:, None] & stable[None, :] &
                (_sine(axis @ axis.T) <= FIT["maximum_peer_sine"]) & close)
        np.fill_diagonal(peer, False)
        supported = peer.sum(axis=1) >= FIT["minimum_peer_count"]
        design = np.stack([along, 0.5*along**2], axis=-1)*peer[:, :, None]
        transposed = np.swapaxes(design, 1, 2)
        coefs = np.linalg.solve(transposed @ design + np.diag([0.05, 0.15]), transposed @ normal)
        # A local PCA axis is unoriented. Reversing it also reverses the fitted
        # linear coefficient, leaving the curve and all distances invariant.
        tangent = (axis + coefs[:, 0, :])*supported[:, None]
        curvature = coefs[:, 1, :]*supported[:, None]
        if not all(np.isfinite(a).all() for a in (ratio, worst, tangent, curvature)):
            raise ArithmeticError("Nonfinite geometry")
        return cls(center, y, axis, tangent, curvature, ratio, worst, supported)

    def predict(self, x, *, full=True):
        offset = x[:, None, :] - self.center

        def winner(distances):
            if not np.isfinite(distances).all():
                raise ArithmeticError("Nonfinite squared distance")
            return self.label[distances.argmin(axis=1)]

        def nearest(residual):
            return winner(_dot(residual, residual))

        raw_line = offset - _dot(offset, self.axis)[..., None]*self.axis
        result = {"local_affine": nearest(raw_line), "center": nearest(offset)}
        v, c = self.tangent, self.curvature
        s = np.zeros(offset.shape[:2])
        residual = offset
        for i in range(1, 5):
            tangent = v + s[..., None]*c
            s = np.clip(s + _dot(residual, tangent)/np.maximum(_dot(tangent, tangent), 1e-20), -LIMIT, LIMIT)
            shift = s[..., None]
            residual = offset - shift*(v + 0.5*shift*c)
            if i == 1:
                result["one"] = nearest(residual)
                result["affine"] = nearest(offset - shift*v)
        result["four"] = nearest(residual)
        if full:
            result["exact"] = winner(exact_distance(offset, v, c))
        return result


def _controls():
    def lda():
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    return {
        "lda": lda(),
        "qda": QuadraticDiscriminantAnalysis(reg_param=0.10),
        "lda2": make_pipeline(PolynomialFeatures(2, include_bias=False), lda()),
        "svm": SVC(C=1, gamma="scale"),
        "logistic": LogisticRegression(C=1, max_iter=500),
        "knn": KNeighborsClassifier(n_neighbors=5),
        "trees": ExtraTreesClassifier(n_estimators=24, random_state=142, n_jobs=1),
    }


def _fit_controls(core):
    controls = _controls()
    for model in controls.values():
        model.fit(core.x, core.y)
    return controls


def _static_predict(controls, x):
    return {name: h.predict(x) for name, h in controls.items()}


def _balanced(y, p):
    return float(np.mean([(y[y == k] == p[y == k]).mean() for k in (0, 1)]))


@dataclass(frozen=True)
class Trained:
    geometry: Geometry
    controls: dict
    champion: str
    cv_scores: dict
    gate: bool

    @classmethod
    def fit(cls, core):
        fold_scores = []
        for fit, valid in core.splits():
            geom = Geometry.fit(fit)
            pred = geom.predict(valid.x, full=False) | _static_predict(_fit_controls(fit), valid.x)
            fold_scores.append({k: _balanced(valid.y, pred[k]) for k in (*STATIC, "four")})
        if len(fold_scores) != 4:
            raise ValueError("Expected exactly four validation folds")
        cv = {k: float(np.mean([v[k] for v in fold_scores])) for k in fold_scores[0]}
        champion = max(STATIC, key=cv.get)
        geom = Geometry.fit(core)
        gate = bool(geom.supported.mean() >= 0.75 and cv["four"] >= 0.80)
        return cls(geom, _fit_controls(core), champion, cv, gate)

    def predict(self, x):
        raw = self.geometry.predict(x)
        result = _static_predict(self.controls, x)
        result.update(local_affine=raw["local_affine"], center=raw["center"], ungated_four=raw["four"])
        baseline = result[self.champion]
        result["cv_champion"] = baseline
        for mode in ("zero", "one", "four", "affine", "exact"):
            result["gated_" + mode] = raw["center" if mode == "zero" else mode] if self.gate else baseline
        if set(result) != set(METHODS):
            raise ValueError("Incomplete method roster")
        if any(not np.isin(p, (0, 1)).all() for p in result.values()):
            raise ArithmeticError("Invalid prediction")
        return {k: result[k] for k in METHODS}

    def diagnostics(self):
        g = self.geometry
        return {
            "gate": self.gate,
            "champion": self.champion,
            "cv_scores": self.cv_scores,
            "support": float(g.supported.mean()),
            "median_eigenvalue_ratio": float(np.median(g.ratio)),
            "median_worst_sine": float(np.median(g.worst_sine)),
        }
