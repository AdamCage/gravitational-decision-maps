"""Static classification from short labeled response segments, one observation at a time."""

from itertools import product
from functools import lru_cache

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp, softmax
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.svm import SVC


@lru_cache(maxsize=16)
def _batches(k):
    """For each size, all subsets and their one-element deletions."""
    groups = []
    for r in range(1, k+1):
        ids = np.array([s for s in range(1 << k) if s.bit_count() == r])
        cols = np.nonzero((ids[:, None] >> np.arange(k)) & 1)[1].reshape(-1, r)
        groups.append((ids, cols, ids[:, None] ^ (1 << cols)))
    return groups


def marginals(logits):
    """Posterior edge probabilities for a bijection, via subset recurrences."""
    k = len(logits)
    if logits.shape != (k, k) or not 1 <= k <= 16 or not np.isfinite(logits).all():
        raise ValueError("Expected finite square evidence with one to sixteen rows")
    f = np.full(1 << k, -np.inf)
    f[0] = 0.0
    for row, (ids, cols, prev) in enumerate(_batches(k)):
        f[ids] = np.logaddexp.reduce(f[prev] + logits[row, cols], axis=1)
    mass = np.zeros(1 << k)
    mass[-1] = 1.0
    edge = np.zeros_like(logits, dtype=float)
    for row in reversed(range(k)):
        ids, cols, prev = _batches(k)[row]
        weights = mass[ids, None]*np.exp(f[prev] + logits[row, cols] - f[ids, None])
        edge[row] = np.bincount(cols.ravel(), weights.ravel(), minlength=k)
        np.add.at(mass, prev, weights)
    if max(np.max(np.abs(edge.sum(axis=i)-1)) for i in (0, 1)) > 1e-10:
        raise ArithmeticError("Inconsistent edge weights")
    return edge


def _sinkhorn(logits, temperature):
    z = logits.copy()/temperature
    for _ in range(64):
        z -= np.logaddexp.reduce(z, axis=1, keepdims=True)
        z -= np.logaddexp.reduce(z, axis=0, keepdims=True)
    return softmax(z, axis=1)


def _log(weight):
    return np.log(weight, out=np.full_like(weight, -np.inf), where=weight > 0)


def certificate(base, components):
    """Lower and upper log-mixture comparisons in floating point."""
    k = components.shape[2]
    top = np.partition(components, -2, axis=2)[:, :, -2:]
    lower = base + top[:, :, 1]
    winner = lower.argmax(axis=1)
    idx = np.arange(len(winner))
    best = lower[idx, winner]
    log_k = lower + np.log(k)
    tight = lower + np.log1p((k-1)*np.exp(top[:, :, 0]-top[:, :, 1]))
    log_k[idx, winner] = tight[idx, winner] = -np.inf
    return best > log_k.max(axis=1), best > tight.max(axis=1)


def _square(x):
    return np.einsum("...i,...i->...", x, x)


def _dot(x, y):
    return np.einsum("...i,...i->...", x, y)


def _linear_models():
    def lda():
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    return {
        "lda": lda(), "qda": QuadraticDiscriminantAnalysis(reg_param=.1),
        "lda2": make_pipeline(PolynomialFeatures(2, include_bias=False), lda()),
        "svm": SVC(), "logistic": LogisticRegression(max_iter=500),
        "knn": KNeighborsClassifier(n_neighbors=5),
        "forest": ExtraTreesClassifier(n_estimators=24, random_state=314, n_jobs=1),
    }


def _local_segments(inputs, test):
    """Full 2^3 switches over pooling, finite extent and directional reliability."""
    k, n, d = inputs.shape
    out = {}
    for pool in (0, 1):
        groups = k if pool else 2*k
        x = inputs.reshape(groups, -1, d)
        centers = x.mean(axis=1)
        displacement = test[:, None]-centers
        def pca(a):
            centered = a-a.mean(axis=1, keepdims=True)
            eig, vec = np.linalg.eigh(centered.transpose(0, 2, 1) @ centered)
            return eig, vec[:, :, -1]
        eig, axis = pca(x)
        stable = eig[:, -1] >= 2*eig[:, -2]
        for g in range(4):
            alt = pca(x[:, np.arange(x.shape[1]) % 4 != g])[1]
            stable &= _dot(axis, alt)**2 >= 1-.35**2
        distances = _square(displacement)
        along = _dot(displacement, axis)
        for bound, guard in product((0, 1), repeat=2):
            s = np.clip(along, -3, 3) if bound else along
            if guard:
                s = s*stable
            dist = distances - 2*along*s+s*s
            out[f"pca_{pool}{bound}{guard}"] = dist.argmin(axis=1)//(groups//k)
            if not guard:
                score = np.logaddexp.reduce(-.5*dist.reshape(len(test), k, -1), axis=2)
                out[f"mix_{pool}{bound}"] = score.argmax(axis=1)
    return out


def estimate(core, nominal):
    """Centered design, independence of observations, no access to test labels."""
    t = core[:, :, 0]
    z = core[:, :, 1:]
    k, n, d = z.shape
    if d != k or np.max(np.abs(t-t[0])) > 1e-12 or abs(t[0].mean()) > 1e-12:
        raise ValueError("Centered balanced calibration design expected")
    info = t[0] @ t[0]
    if not info > 0:
        raise ValueError("Positive slope information required")
    a_sd = nominal["intercept_sd"]
    b_sd = nominal["shared_slope_sd"]
    sigma = nominal["noise_sd"]
    h = nominal["gain"]
    v = sigma**2/info
    ma = z.mean(axis=1)
    slopes = np.einsum("kn,knd->kd", t, z)/info
    va = 1/(1/a_sd**2+n/sigma**2)
    vb = 1/(1/b_sd**2+k/v)
    a = ma*(n*va/sigma**2)
    b = vb*(slopes.sum(axis=0)-h)/v
    logits = h*slopes/v
    return a, b, va, vb, ma, slopes, logits, v


def predict(core, test, nominal, *, generic=True, diagnostics=False):
    """core is class x row x [condition,response]. Predictions share this input."""
    k = len(core)
    a, b, va, vb, ma, slopes, logits, v = estimate(core, nominal)
    sigma, h = nominal["noise_sd"], nominal["gain"]
    t, z = test[:, :1], test[:, 1:]
    w = sigma**2 + va + t*t*vb
    residual = z[:, None, :] - a - t[:, None]*b
    base = -.5*_square(residual)/w
    tilt = t[:, None]*h*residual/w[:, None]
    edge = marginals(logits)
    independent = softmax(logits - h*b/v, axis=1)
    hard = np.eye(k)[linear_sum_assignment(-logits)[1]]
    out = {}

    def read(name, scores):
        if not np.isfinite(scores).all():
            raise ArithmeticError("Nonfinite class scores")
        out[name] = scores.argmax(axis=1)

    def integrate(weight):
        return base + logsumexp(tilt+_log(weight), axis=2)

    def plugin(weight):
        return -.5*_square(residual - t[:, None]*h*weight)/w

    read("joint", integrate(edge))
    read("mean_joint", plugin(edge))
    read("map_joint", plugin(hard))
    read("independent", integrate(independent))
    read("mean_independent", plugin(independent))
    read("max_mixture", base + (tilt+_log(edge)).max(axis=2))
    for label, temp in (("sinkhorn", 1.), ("sinkhorn_sharp", .65), ("sinkhorn_soft", 1.35)):
        read(label, integrate(_sinkhorn(logits, temp)))
    read("one_shared", -_square(residual-t[:, None]*h/k))
    read("centroid", -_square(z[:, None, :]-ma))
    read("class_ols", -_square(z[:, None, :]-ma-t[:, None]*slopes))
    shared = slopes.mean(axis=0)
    read("pooled_ols", -_square(z[:, None, :]-ma-t[:, None]*shared))
    variance = h**2/k
    shrink = variance/(variance+v)
    ridge = shared + shrink*(slopes-shared)
    read("partial_pool", -_square(z[:, None, :]-a-t[:, None]*ridge))
    # Mixture against an isotropic Gaussian approximation with identical first
    # and second moments for each output coordinate.
    e = edge[None, :, :]
    diag_var = w[:, None]+(h*t[:, None])**2*e*(1-e)
    read("diag_predictive", -.5*np.sum(np.log(diag_var)+(residual-t[:, None]*h*e)**2/diag_var, axis=2))
    # Full covariance of the discrete support is diag(p)-p*p^T.
    cov = np.eye(k)*edge[:, None, :]-edge[:, :, None]*edge[:, None, :]
    evals, vecs = np.linalg.eigh(cov)
    rot = np.einsum("nki,kij->nkj", residual-t[:, None]*h*e, vecs)
    full_var = w[:, None]+(h*t[:, None])**2*evals
    read("full_predictive", -.5*np.sum(np.log(full_var)+rot**2/full_var, axis=2))
    # Independent Bernoulli channel shifts instead of an exclusive support.
    log_odds = logits - h*b/v - h*h/(2*v) - np.log(k-1)
    shifted = tilt - .5*(h*t[:, None])**2/w[:, None]
    read("independent_channels", base + np.sum(np.logaddexp(0, shifted+log_odds)
                                               - np.logaddexp(0, log_odds), axis=2))
    out.update(_local_segments(core, test))
    if generic:
        labels = np.repeat(np.arange(k), core.shape[1])
        train = core.reshape(-1, k+1)
        for name, model in _linear_models().items():
            out[name] = model.fit(train, labels).predict(test)
    if diagnostics:
        coarse, tight = certificate(base, tilt + _log(edge))
        post = softmax(integrate(edge), axis=1)
        i = np.arange(len(test))
        gain = post[i, out["joint"]] - post[i, out["independent"]]
        if not np.isfinite(post).all() or np.min(gain) < -1e-12:
            raise ArithmeticError("Invalid posterior probabilities")
        return out, edge, {"coarse": coarse.tolist(), "tight": tight.tolist(),
                           "model_conditional_gain": float(gain.mean())}
    return out, edge
