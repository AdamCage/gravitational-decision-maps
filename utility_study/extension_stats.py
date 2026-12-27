"""Paired inference for the new 30-repeat evaluation with five shared calibrations."""

from functools import lru_cache

import numpy as np

from . import metrics


REPEATS = 30
WINDOWS = 16
PAYLOAD = 64
CALIBRATIONS = 5
DRAWS = 10_000
REPEAT_SEED = 1039721
PAIR_SEED = 1039741


def _probes(x, name):
    counts = metrics._indices(x, name, (REPEATS, WINDOWS))
    if not np.isin(counts, metrics.BUDGETS).all():
        raise ValueError(f"{name} must contain only {metrics.BUDGETS}")
    return counts.astype(np.int64)


def _multiplicities(indices, width):
    """Count selected units in each draw. The same weights apply to both policies."""
    offsets = width*np.arange(len(indices))[:, None]
    counts = np.bincount((indices+offsets).ravel(), minlength=width*len(indices))
    return counts.reshape(-1, width)


@lru_cache(maxsize=1)
def _plan():
    """Cache only the draw plan. No prediction, label or price enters the cache."""
    rng = np.random.default_rng(REPEAT_SEED)
    draws = rng.integers(REPEATS, size=(DRAWS, REPEATS))
    runs = _multiplicities(draws, REPEATS).astype(np.float64)

    width = WINDOWS//2
    pairs = np.empty((DRAWS, REPEATS*width))
    rng = np.random.default_rng(PAIR_SEED)
    for i in range(REPEATS):
        indices = rng.integers(width, size=(DRAWS, width))
        pairs[:, i*width:(i+1)*width] = _multiplicities(indices, width)

    # Each ordered tuple has equal mass, including repeated count vectors.
    ordered = np.indices((CALIBRATIONS,)*CALIBRATIONS).reshape(CALIBRATIONS, -1).T
    groups = _multiplicities(ordered, CALIBRATIONS).astype(np.float64)
    for plan in (runs, pairs, groups):
        plan.flags.writeable = False
    return runs, pairs, groups


def compare(pred, reference, labels, probes, reference_probes, price):
    """Report candidate minus reference on 30 x 16 x 64 aligned payload examples.

    The first three arguments are nonnegative integer class IDs of shape
    (30,16,64). Both probe arrays have shape (30,16) and values 0,1,2,4,8.
    price is a finite nonnegative cost in correct answers per probe. The caller
    verifies distinct payload IDs, the new channel assigned to each repeat and
    the calibration assignment. Repeat r belongs to calibration r % 5.

    Write H for correct payloads, P for probes and N for payload count. delta_pp,
    utility_pp and throughput_pp compare 100 H/N, 100 (H - price P)/N and
    100 H/(N+P). wins and losses count corrections and newly incorrect answers.
    changed counts all disagreements. by_replicate_pp and by_calibration_pp
    report utility differences ordered by repeat (0..29) or calibration (0..4).

    All intervals use linear 2.5/97.5 percentiles and paired draws of both
    correct-answer and probe counts. ci95_pp, accuracy_ci95_pp and
    throughput_ci95_pp use 10,000 samples of 30 complete repeats with replacement,
    default_rng(1039721).integers(30, size=(10000,30)). Both throughput
    denominators are recomputed from pooled counts within each draw.

    fits_ci95_pp uses all 5**5 ordered draws of five whole calibration groups,
    including all six repeats per selected group. paired2_ci95_pp resamples
    eight disjoint adjacent window pairs (0,1),...,(14,15) within each repeat,
    default_rng(1039741).integers(8, size=(30,10000,8)). Both are utility
    sensitivities. The main repeat interval does not capture dependence from
    shared calibration examples. The group interval has only five distinct
    groups. None of the schemes retrains a model or reselects an action.
    """
    shape = (REPEATS, WINDOWS, PAYLOAD)
    a = metrics._indices(pred, "pred", shape)
    b = metrics._indices(reference, "reference", shape)
    y = metrics._indices(labels, "labels", shape)
    pa = _probes(probes, "probes")
    pb = _probes(reference_probes, "reference_probes")
    price = metrics._price(price)
    n = y.size
    ha, hb = a == y, b == y
    wins = int(np.count_nonzero(ha & ~hb))
    losses = int(np.count_nonzero(hb & ~ha))

    # Integer counts are exactly representable in float64 at these sizes.
    windows = np.stack((ha.sum(2), hb.sum(2), pa, pb), axis=-1).astype(np.float64)
    totals = windows.sum(1)
    ca, cb, qa, qb = totals.sum(0)
    net = windows[:, :, (0, 2)]-windows[:, :, (1, 3)]
    each = net.sum(1)
    groups = np.stack([each[g::CALIBRATIONS].sum(0) for g in range(CALIBRATIONS)])
    pairs = net[:, ::2]+net[:, 1::2]
    wr, wp, wg = _plan()
    da, db, ra, rb = (wr@totals).T
    hp, pp = (wp@pairs.reshape(-1, 2)).T
    hg, pg = (wg@groups).T
    return dict(
        delta_pp=100.*(wins-losses)/n,
        utility_pp=float(metrics._utility(ca-cb, qa-qb, n, price)),
        throughput_pp=float(metrics._throughput(ca, cb, qa, qb, n)),
        wins=wins, losses=losses, changed=int(np.count_nonzero(a != b)),
        by_replicate_pp=metrics._utility(each[:, 0], each[:, 1], n//REPEATS, price).tolist(),
        by_calibration_pp=metrics._utility(groups[:, 0], groups[:, 1], n//CALIBRATIONS, price).tolist(),
        ci95_pp=metrics._interval(metrics._utility(da-db, ra-rb, n, price)),
        accuracy_ci95_pp=metrics._interval(100.*(da-db)/n),
        throughput_ci95_pp=metrics._interval(metrics._throughput(da, db, ra, rb, n)),
        fits_ci95_pp=metrics._interval(metrics._utility(hg, pg, n, price)),
        paired2_ci95_pp=metrics._interval(metrics._utility(hp, pp, n, price)),
    )
