"""Compact local corrections to an affine calibration, with no target labels."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh
from scipy.special import softmax
from sklearn.cluster import KMeans


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def contrasts(a):
    return a - a.mean(axis=1, keepdims=True)


def pairs(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or len(x) < 2 or y.shape[1] < 2:
        raise ValueError("Expected paired input and score matrices with two or more rows and classes")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Missing or non-finite data")
    return x, contrasts(y)


@dataclass
class Affine:
    w: np.ndarray
    b: np.ndarray

    def __call__(self, x):
        return x @ self.w + self.b

    @property
    def size(self):
        return self.w.nbytes + self.b.nbytes


def ridge_path(x, target, base, penalties):
    """Residual ridge and exact deleted-row errors, holding the sum penalty n*alpha fixed."""
    x, target = pairs(x, target)
    delta = target - base(x)
    n = len(x)
    mx, my = x.mean(axis=0), delta.mean(axis=0)
    centered = x-mx
    eig, vec = eigh(centered.T @ centered)
    z = centered @ vec
    rhs = z.T @ (delta-my)
    for alpha in penalties:
        if alpha <= 0 or not np.isfinite(alpha):
            raise ValueError("Ridge penalties must be finite and positive")
        inv = 1/(np.maximum(eig, 0.) + n*alpha)
        w = vec @ (rhs * inv[:, None])
        g = Affine(base.w + w, base.b + my - mx@w)
        one_minus = 1 - 1/n - (z*z)@inv
        if np.any(one_minus < 1e-10):
            raise ArithmeticError("Unstable deletion leverage")
        yield alpha, g, (target-g(x))/one_minus[:, None]


def fit_cells(keys, residual, scores, count, grouping, seed):
    if not 1 <= count <= len(keys):
        raise ValueError("Invalid memory size")
    if grouping == "keys":
        design = keys
    elif grouping == "joint":
        design = np.c_[keys, unit(residual)]
    elif grouping == "rivals":
        opponents = np.argsort(-scores, axis=1, kind="stable")[:, :2]
        eye = np.eye(scores.shape[1])
        design = np.c_[keys, eye[opponents[:, 0]] - eye[opponents[:, 1]]]
    else:
        raise ValueError("Invalid grouping")
    group = KMeans(n_clusters=count, n_init=1, max_iter=40, random_state=seed).fit_predict(design)
    # Discard empty clusters, including coincident sites.
    return np.unique(group, return_inverse=True)[1]


@dataclass
class Memory:
    mean: np.ndarray
    keys: np.ndarray
    log_count: np.ndarray
    compressed: np.ndarray
    basis: np.ndarray
    spread: np.ndarray
    radius: np.ndarray
    error_range: np.ndarray
    truncation: np.ndarray

    @property
    def size(self):
        return sum(a.nbytes for a in vars(self).values())

    @classmethod
    def fit(cls, x, residual, scores, count, rank, grouping="keys", seed=0):
        """One unit of memory represents a group of training examples."""
        x, residual = pairs(x, residual)
        if rank < 1 or scores.shape != residual.shape:
            raise ValueError("Invalid rank or score matrix")
        mean = x.mean(0)
        keys = unit(x-mean)
        group = fit_cells(keys, residual, scores, count, grouping, seed)
        n = np.bincount(group)
        def reduce_rows(a):
            b = np.zeros((len(n), a.shape[1]))
            np.add.at(b, group, a)
            return b/n[:, None]
        centers = reduce_rows(keys)
        avg = reduce_rows(residual)
        radius = np.zeros(len(n))
        np.maximum.at(radius, group, np.linalg.norm(keys-centers[group], axis=1))
        _, v = eigh(residual.T @ residual)
        basis = v[:, -rank:].T.copy()
        value = avg @ basis.T
        err = avg - value @ basis
        # The largest coordinate-wise deviation bounds any pairwise deviation by twice this value.
        truncation = np.max(np.abs(err), axis=0)
        spread = np.sqrt(reduce_rows((residual-avg[group])**2).mean(axis=1))
        return cls(mean, centers, np.log(n), value, basis, spread, radius,
                   np.ptp(residual, axis=0), truncation)

    def evaluate(self, x, gamma, steps=0):
        """Soft lookup after zero, one or two exponential-Euler half updates."""
        if not (np.isfinite(gamma) and gamma > 0) or steps not in (0,1,2):
            raise ValueError("Invalid inverse bandwidth or number of steps")
        q = unit(x-self.mean)
        offset = self.log_count - gamma*(self.keys**2).sum(1)/2
        for t in range(steps+1):
            weights = softmax(gamma*(q @ self.keys.T)+offset, axis=1)
            if t < steps:
                q = .5*(q + weights @ self.keys)
        # A local dispersion diagnostic, not a population confidence interval.
        avg = weights @ self.compressed
        variance = (weights @ (self.spread**2 + (self.compressed**2).sum(1)/self.basis.shape[1])
                    - (avg**2).sum(1)/self.basis.shape[1])
        neff = 1 / ((weights**2)@np.exp(-self.log_count))
        return avg@self.basis, np.sqrt(np.maximum(variance, 0)/neff), neff

    def static_error(self, x, gamma):
        """Pointwise score error versus full attention on original keys and residuals.

        Valid for the static lookup in real arithmetic. This float evaluation does
        not use directed rounding. No guarantee versus unknown class labels.
        """
        if not (np.isfinite(gamma) and gamma > 0):
            raise ValueError("Invalid inverse bandwidth")
        q = unit(x-self.mean)
        dist = np.sqrt(np.maximum((q*q).sum(1)[:,None] +
                                  (self.keys**2).sum(1) - 2*q@self.keys.T, 0.))
        delta = gamma * ((dist + .5*self.radius)*self.radius).max(1)
        return np.tanh(delta[:,None]) * self.error_range + self.truncation


def combine(g, lookup, coefficient, guard=0.):
    """Reject ambiguous changes, keeping the complete original score vector on fallback."""
    correction, scatter, support = lookup
    proposed = g + coefficient*correction
    if guard > 0:
        top = np.partition(proposed, -2, axis=1)[:, -2:]
        use = (support >= 4) & (top[:,1]-top[:,0] > guard*abs(coefficient)*scatter)
        return np.where(use[:,None], proposed, g)
    return proposed
