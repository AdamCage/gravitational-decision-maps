"""Calibration-only sparse inverse and coordinate-shared neural controls."""

from dataclasses import dataclass
import pickle
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from threadpoolctl import threadpool_limits

from gdm_estimators.adaptive import _response


LIMIT = 2 * 1024**2
PENALTIES = (.6, 1.4, 2.8)
STEPS = 48
SHORTLIST = 4
HIDDEN = (48, 24)
EPOCHS = (6, 12, 18)
RIDGE = .25


def _matrix(x, d=None):
    a = np.asarray(x)
    if (a.ndim != 2 or not a.size or a.shape[1] < 3 or a.dtype.kind not in "iuf"
            or (d is not None and a.shape[1] != d) or not np.isfinite(a).all()
            or np.max(np.abs(a.astype(float))) > 1e12):
        raise ValueError("Expected finite aligned score matrices of magnitude at most 1e12")
    return np.ascontiguousarray(a, dtype=np.float64)


def _pair(x, z, d=None):
    x = _matrix(x, d)
    z = _matrix(z, x.shape[1])
    if (x.shape != z.shape or np.max(abs(z.mean(1))) > 1e-5
            or np.max(abs((z*z).mean(1)-1.)) > 1e-5):
        raise ValueError("Expected one standardized outgoing vector per input")
    return x, z


def _guard(x, repaired):
    d = x.shape[1]
    clean = (abs(x.sum(1)) <= .00051*d) & (abs((x*x).sum(1)-d) <= .00102*d)
    return np.where(clean[:, None], x, repaired)


def _metrics(output, z):
    if output.shape != z.shape or not np.isfinite(output).all():
        raise ArithmeticError("Invalid restored scores")
    hits = int(np.count_nonzero(output.argmax(1) == z.argmax(1)))
    mse = float(np.mean((output-z)**2))
    return dict(hits=hits, mse=mse)


def _key(row):
    return row["hits"], -row["mse"]


def _prototypes(z):
    """Smooth each clean-head conditional mean with three pseudo-observations."""
    d = z.shape[1]
    labels = z.argmax(1)
    peak = z.max(1).mean()
    prior = np.full((d, d), -peak/(d-1))
    np.fill_diagonal(prior, peak)
    sums = 3*prior
    np.add.at(sums, labels, z)
    return sums / (3+np.bincount(labels, minlength=d))[:, None]


def _precision(centered):
    return np.linalg.inv(centered.T@centered/len(centered) + RIDGE*np.eye(centered.shape[1]))


def _soft(x, threshold):
    return np.sign(x)*np.maximum(abs(x)-threshold, 0.)


def _accelerated_ista(linear, hessian, lam, initial):
    """Accelerated proximal gradient with constant strongly convex momentum."""
    spectrum = np.linalg.eigvalsh(hessian)
    if spectrum[0] <= 0.:
        raise ArithmeticError("The sparse Hessian must be positive definite")
    step = 1./spectrum[-1]
    ratio = np.sqrt(spectrum[0]*step)
    momentum = (1.-ratio)/(1.+ratio)
    a = initial
    y = initial
    for _ in range(STEPS):
        updated = _soft(y + step*(linear-y@hessian), step*lam)
        y = updated + momentum*(updated-a)
        a = updated
    # Fixed-point diagnostic, not a stopping decision based on other images.
    residual = a-_soft(a+step*(linear-a@hessian), step*lam)
    ratio = np.max(abs(residual), axis=1)/np.maximum(1., np.max(abs(a), axis=1))
    return a, ratio


class _Control:
    @property
    def info(self):
        return dict(self.summary, bytes=len(pickle.dumps(self, protocol=5)), bytes_format="pickle5")


@dataclass
class _Sparse(_Control):
    bank: np.ndarray
    precision: np.ndarray
    centers: np.ndarray
    penalty: float
    summary: dict

    def _candidates(self, x):
        if len(self.centers) == 1:
            return np.broadcast_to(self.centers, (len(x), 1, x.shape[1]))
        # Rank prototypes using clipped inputs. Include the observed winner.
        clipped = np.clip(self.centers, -2., 2.)
        rank = np.clip(x, -2., 2.) @ clipped.T - .5*(clipped*clipped).sum(1)
        rank[np.arange(len(x)), x.argmax(1)] = np.inf
        labels = np.argsort(-rank, axis=1, kind="stable")[:, :SHORTLIST]
        return self.centers[labels]

    def _restore(self, x):
        n, d = x.shape
        means = self._candidates(x)
        delta = (x[:, None, :]-means).reshape(-1, d)
        b, p = self.bank, self.precision
        a, ratios = _accelerated_ista(
            delta @ (p@b.T), b@p@b.T, self.penalty, delta@np.linalg.inv(b)
        )
        error = a@b
        r = delta-error
        cost = .5*np.sum((r@p)*r, axis=1) + self.penalty*np.sum(abs(a), axis=1)
        choice = cost.reshape(n, -1).argmin(1)
        out = x-error.reshape(n, -1, d)[np.arange(n), choice]
        return _guard(x, out), ratios

    def transform(self, X):
        x = _matrix(X, len(self.bank))
        with threadpool_limits(limits=1):
            return np.vstack([self._restore(x[i:i+256])[0] for i in range(0, len(x), 256)])


def _sparse(z, xv, zv, bank):
    centers = _prototypes(z)
    mean = z.mean(0, keepdims=True)
    priors = (("global", mean, _precision(z-mean)),
              ("prototype", centers, _precision(z-centers[z.argmax(1)])))
    models = []
    for mode, b in (("axes", np.eye(len(bank))), ("bank", bank)):
        for kind, means, precision in priors:
            for penalty in PENALTIES:
                model = _Sparse(b, precision, means, penalty, {})
                out, ratios = model._restore(xv)
                model.summary = dict(**_metrics(out, zv), basis=mode, prior=kind,
                                     penalty=penalty, iterations=STEPS, ridge=RIDGE,
                                     shortlist=min(len(bank), SHORTLIST) if kind == "prototype" else 1,
                                     max_relative_step=float(ratios.max()),
                                     fraction_above_1e_4=float(np.mean(ratios > 1e-4)))
                models.append(model)
    best = max(models, key=lambda m: _key(m.summary))
    best.summary = dict(best.summary, grid=[m.summary for m in models],
                        solver="accelerated_ista", fixed_iterations=True)
    return best


@dataclass
class _Context:
    bank: np.ndarray
    inverse: np.ndarray
    mean: np.ndarray
    conditional: np.ndarray
    patterns: np.ndarray


def _context(z, bank):
    mean = z.mean(0)
    precision = _precision(z-mean)
    conditional = -precision / precision.diagonal()
    np.fill_diagonal(conditional, 0.)
    patterns = _prototypes(z)
    np.fill_diagonal(patterns, 0.)
    return _Context(bank, np.linalg.inv(bank), mean, conditional, patterns)


def _margin(x):
    first_two = np.partition(x, -2, axis=1)[:, -2:]
    return x - np.where(x == first_two[:, 1:], first_two[:, :1], first_two[:, 1:])


def _features(x, ctx):
    """Rows are ordered by image first, coordinate second. No target is an input."""
    d = x.shape[1]
    bound = np.sqrt(d-1)
    v = np.clip(x, -2*bound, 2*bound)
    median = np.median(v, axis=1, keepdims=True)
    scale = np.maximum(.15, 1.4826*np.median(abs(v-median), axis=1, keepdims=True))
    latent = v@ctx.inverse
    tentative = v - _soft(latent, 1.5)@ctx.bank
    side = ctx.bank - np.eye(d)
    energy = (v*v).sum(1, keepdims=True)-d
    total = v.sum(1, keepdims=True)
    cols = [v, abs(v), _margin(v), (v-median)/scale, abs(x)>bound, median, scale,
            energy, total, v-total, latent, abs(latent), tentative, _margin(tentative),
            v@side.T, (v@side.T)-v*(side*side).sum(1)]
    for scores in (v, tentative):
        clipped = np.clip(scores, -2., 2.)
        estimate = (clipped-ctx.mean)@ctx.conditional + ctx.mean
        alignment = clipped@ctx.patterns.T
        cols.extend((estimate, scores-estimate, alignment, _margin(alignment)))
    out = np.empty(x.shape+(len(cols),), dtype=np.float32)
    for j, values in enumerate(cols):
        out[:, :, j] = values
    return out.reshape(x.size, -1)


def _oof(x, z):
    # Refit both the response and context without any target from this fold.
    features = []
    for fold in np.array_split(np.arange(len(x)), 4):
        keep = np.ones(len(x), dtype=bool)
        keep[fold] = False
        bank = _response(x[keep]-z[keep])
        features.append(_features(x[fold], _context(z[keep], bank)))
    return np.concatenate(features)


@dataclass
class _Neural(_Control):
    context: _Context
    mean: np.ndarray
    scale: np.ndarray
    weights: list
    biases: list
    summary: dict

    def _normalize(self, x):
        f = _features(x, self.context)
        return np.clip((f-self.mean)/self.scale, -10., 10.)

    def _forward(self, features):
        out = features
        for w, b in zip(self.weights[:-1], self.biases[:-1], strict=True):
            out = np.maximum(0., out@w + b)
        return out@self.weights[-1] + self.biases[-1]

    def transform(self, X):
        x = _matrix(X, len(self.context.bank))
        with threadpool_limits(limits=1):
            rows = []
            for i in range(0, len(x), 256):
                q = x[i:i+256]
                pred = self._forward(self._normalize(q)).reshape(q.shape)
                rows.append(_guard(q, pred))
            return np.vstack(rows)


def _neural(x, z, xv, zv, bank, seed):
    features = _oof(x, z)
    mean = features.mean(0, dtype=np.float64).astype(np.float32)
    scale = np.maximum(features.std(0, dtype=np.float64), 1e-3).astype(np.float32)
    features = np.clip((features-mean)/scale, -10., 10.)
    target = z.ravel().astype(np.float32)
    # Increase the cost of misestimating the clean winner, using only training z.
    winner = z.argmax(1)[:, None] == np.arange(z.shape[1])
    weight = (1. + 3.*winner.ravel()).astype(np.float32)
    ctx = _context(z, bank)
    net = MLPRegressor(hidden_layer_sizes=HIDDEN, solver="adam", activation="relu",
                       alpha=.0001, learning_rate_init=.002, batch_size=min(1024, len(target)),
                       early_stopping=False, random_state=np.random.RandomState(seed))
    candidates = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        for epoch in range(1, max(EPOCHS)+1):
            net.partial_fit(features, target, sample_weight=weight)
            if epoch in EPOCHS:
                model = _Neural(ctx, mean, scale, [w.copy() for w in net.coefs_],
                                [b.copy() for b in net.intercepts_], {})
                model.summary = dict(**_metrics(model.transform(xv), zv), epochs=epoch,
                                     train_loss=float(net.loss_))
                candidates.append(model)
    best = max(candidates, key=lambda m: _key(m.summary))
    best.summary = dict(best.summary, checkpoints=[m.summary for m in candidates],
                        optimizer="adam", hidden=list(HIDDEN), features=len(mean),
                        seed=seed, winner_weight=4., crossfit=4, learning_rate=.002,
                        batch_size=net.batch_size, alpha=net.alpha, fixed_epochs=True,
                        warnings=[dict(category=w.category.__name__, message=str(w.message)) for w in caught])
    return best


def fit_controls(x, z, xv, zv, bank, seed):
    """Train controls on paired scores, selecting on validation teacher agreement then MSE.

    bank must be AdaptiveScoreRepair's row-oriented response fitted on x,z only.
    No current-channel probes, test vectors or class labels are used.
    """
    x, z = _pair(x, z)
    d = x.shape[1]
    xv, zv = _pair(xv, zv, d)
    matrix = _matrix(bank, d).copy()
    if (matrix.shape != (d, d) or not np.all(np.diag(matrix) == 1.)
            or np.any(abs(matrix-np.eye(d)).sum(1) > .80000001)):
        raise ValueError("Expected a peak-normalized row response with bounded side mass")
    if len(x) < 32 or not isinstance(seed, (int, np.integer)) or isinstance(seed, bool) or not 0 <= seed < 2**32:
        raise ValueError("Need at least 32 training pairs and a uint32 seed")
    with threadpool_limits(limits=1):
        controls = dict(sparse=_sparse(z, xv, zv, matrix),
                        neural=_neural(x, z, xv, zv, matrix, int(seed)))
    for name, model in controls.items():
        if model.info["bytes"] > LIMIT:
            raise ArithmeticError(f"{name} exceeds the 2 MiB model budget")
    return controls
