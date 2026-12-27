"""Paired utility, accuracy and payload efficiency of fixed recorded decisions."""

from functools import lru_cache
from numbers import Real

import numpy as np


REPEATS = 5
WINDOWS = 16
DRAWS = 10_000
WINDOW_SEED = 1037421
PAIR_SEED = 1037479
BUDGETS = (0, 1, 2, 4, 8)


def _indices(values, name, shape):
    a = np.asarray(values)
    if a.shape != shape or a.dtype.kind not in "iu" or np.any(a < 0):
        raise ValueError(f"{name} must be a nonnegative integer array of shape {shape}")
    # Comparing mixed int64 and uint64 can otherwise silently round large IDs.
    return a.astype(np.uint64, copy=False)


def _counts(values, name):
    a = _indices(values, name, (REPEATS, WINDOWS))
    if not np.isin(a, BUDGETS).all():
        raise ValueError(f"{name} must contain only {BUDGETS}")
    return a.astype(np.int64)


def _price(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("price must be a nonnegative finite scalar")
    try:
        price = float(value)
    except OverflowError as exc:
        raise ValueError("price cannot be represented as a float") from exc
    if not np.isfinite(price) or price < 0:
        raise ValueError("price must be a nonnegative finite scalar")
    return price


@lru_cache(maxsize=3)
def _weights(unit):
    """Fixed multiplicities. Only the sampling plan is cached, never outcomes."""
    if unit == "fits":
        # One row per ordered 5-tuple, including repeated count vectors.
        picks = np.indices((REPEATS,)*REPEATS).reshape(REPEATS, -1).T
        columns = REPEATS
    else:
        width, seed = {"windows": (WINDOWS, WINDOW_SEED), "pairs": (WINDOWS//2, PAIR_SEED)}[unit]
        rng = np.random.default_rng(seed)
        sampled = rng.integers(width, size=(REPEATS, DRAWS, width))
        sampled += width*np.arange(REPEATS)[:, None, None]
        columns = REPEATS*width
        picks = sampled.transpose(1, 0, 2).reshape(DRAWS, columns)
    offsets = columns*np.arange(len(picks))[:, None]
    counts = np.bincount((picks+offsets).ravel(), minlength=columns*len(picks))
    weights = counts.reshape(-1, columns).astype(np.float64)
    weights.flags.writeable = False
    return weights


def _interval(values):
    return np.percentile(values, [2.5, 97.5], method="linear").tolist()


def _utility(net_hits, net_probes, n, price):
    # Subtract paired counts before pricing. This keeps equal costs cancelled
    # even at very high prices. Scale first only if an intermediate overflows.
    with np.errstate(over="ignore", invalid="ignore"):
        result = 100.*(net_hits-price*net_probes)/n
        if not np.all(np.isfinite(result)):
            result = 100.*net_hits/n - price*(100.*net_probes/n)
    if not np.all(np.isfinite(result)):
        raise ValueError("utility exceeds the finite floating-point range")
    return result


def _throughput(a, b, pa, pb, n):
    # Use a common denominator only for draws with equal transmission counts.
    return np.where(pa == pb, 100.*(a-b)/(n+pa), 100.*(a/(n+pa)-b/(n+pb)))


def compare(pred, reference, labels, probes, reference_probes, price):
    """Compare two policies on the same payload frames, candidate minus reference.

    Class arrays have shape (5, 16, n). Probe counts have shape (5, 16).
    The price is expressed in correct payload answers per extra probe.
    ci95_pp, paired2_ci95_pp, fits_ci95_pp and by_replicate_pp describe
    utility. Accuracy and throughput have separately named window intervals.
    No fitted policy is re-optimized or run again during resampling.
    """
    y = np.asarray(labels)
    if y.ndim != 3 or y.shape[:2] != (REPEATS, WINDOWS) or not y.shape[-1]:
        raise ValueError("Expected labels of shape (5, 16, n) with n > 0")
    y = _indices(y, "labels", y.shape)
    a = _indices(pred, "pred", y.shape)
    b = _indices(reference, "reference", y.shape)
    pa = _counts(probes, "probes")
    pb = _counts(reference_probes, "reference_probes")
    price = _price(price)

    ha, hb = a == y, b == y
    wins = int(np.count_nonzero(ha & ~hb))
    losses = int(np.count_nonzero(hb & ~ha))
    n = y.size
    # Four columns per window preserve both denominators for each paired draw.
    counts = np.stack((ha.sum(2), hb.sum(2), pa, pb), axis=-1).astype(np.float64)
    ta, tb, ca, cb = counts.sum(axis=(0, 1))
    wa, wb, qa, qb = (_weights("windows") @ counts.reshape(-1, 4)).T
    paired = np.stack((counts[:, :, 0]-counts[:, :, 1], pa-pb), axis=-1)
    pairs = paired[:, ::2] + paired[:, 1::2]
    pair_hits, pair_cost = (_weights("pairs") @ pairs.reshape(-1, 2)).T
    fits = paired.sum(1)
    fit_hits, fit_cost = (_weights("fits") @ fits).T

    return dict(
        delta_pp=100.*(wins-losses)/n,
        utility_pp=float(_utility(ta-tb, ca-cb, n, price)),
        throughput_pp=float(_throughput(ta, tb, ca, cb, n)),
        wins=wins, losses=losses, changed=int(np.count_nonzero(a != b)),
        ci95_pp=_interval(_utility(wa-wb, qa-qb, n, price)),
        paired2_ci95_pp=_interval(_utility(pair_hits, pair_cost, n, price)),
        fits_ci95_pp=_interval(_utility(fit_hits, fit_cost, n, price)),
        by_replicate_pp=_utility(fits[:, 0], fits[:, 1], n//REPEATS, price).tolist(),
        accuracy_ci95_pp=_interval(100.*(wa-wb)/n),
        throughput_ci95_pp=_interval(_throughput(wa, wb, qa, qb, n)),
    )
