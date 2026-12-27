"""Paired top-1 contrasts for time-ordered measurements and score diagnostics.

Each row must represent a distinct test frame. The caller must verify frame IDs
and separation from calibration data. The arrays here contain no frame IDs.
"""
import numpy as np


RESAMPLES = 10_000
REQUIRED = {"profile", "selected", "raw", "clean"}


def _vector(x, name, n=None):
    a = np.asarray(x)
    if (a.ndim != 1 or a.dtype.kind not in "iu" or not len(a)
            or (n is not None and len(a) != n) or a.min() < 0
            or int(a.max()) > np.iinfo(np.int64).max):
        raise ValueError(f"{name} must be a nonempty aligned vector of nonnegative integers")
    return a.astype(np.int64, copy=False)


def _design(block, replicate, n):
    b = _vector(block, "block", n)
    r = _vector(replicate, "replicate", n)
    starts = np.flatnonzero(np.r_[True, r[1:] != r[:-1]])
    ids = r[starts]
    if len(np.unique(ids)) != len(ids):
        raise ValueError("A replicate occurs in multiple disjoint runs")
    if np.ptp(np.diff(np.r_[starts, n])):
        raise ValueError("Replicates must contain equal numbers of frames")
    # A block number can restart at any nonnegative value in a new run.
    b = b.reshape(len(ids), -1)
    changes = np.diff(b, axis=1)
    if np.any((changes != 0) & (changes != 1)):
        raise ValueError("Expected consecutive time blocks within each replicate")
    boundaries = changes[0].nonzero()[0] + 1
    counts = np.diff(np.r_[0, boundaries, b.shape[1]])
    if (len(counts) % 2 or np.ptp(counts) or np.any(changes != changes[0])):
        raise ValueError("Expected the same even number of equal-sized blocks in every run")
    return ids.tolist(), len(counts), int(counts[0])


def _interval(totals, rows, seed):
    """Draw all methods on the same resampled time blocks, independently by run."""
    _, blocks, methods = totals.shape
    sampled = np.zeros((RESAMPLES, methods), dtype=np.int64)
    rng = np.random.default_rng(seed)
    # Chunk the draws so there is no (10000, blocks, methods) temporary.
    batch = max(1, 1_000_000 // (blocks * methods))
    for run in totals:
        for start in range(0, RESAMPLES, batch):
            part = sampled[start:start + batch]
            picks = rng.integers(0, blocks, size=(len(part), blocks))
            part += run[picks].sum(axis=1)
    return np.percentile(100. * sampled / rows, [2.5, 97.5], axis=0).T.tolist()


def summarize(pred, labels, block, replicate, seed=622111):
    """Compare profile minus each alternative in percentage points.

    The replicate order is the acquisition order. Intervals condition on those
    runs. Within each run, draw B whole blocks with replacement per bootstrap
    replicate, where B is the observed block count. The sensitivity interval samples
    B/2 adjacent disjoint pairs, starting at the first block, using seed+1.
    Accuracy is a fraction. The remaining counts are pooled over all frames.
    """
    if not isinstance(seed, (int, np.integer)) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    seed = int(seed)
    if (not isinstance(pred, dict) or not REQUIRED <= pred.keys()
            or not all(isinstance(k, str) and k.strip() for k in pred)):
        raise ValueError("Expected named predictions including profile, selected, raw and clean")
    y = _vector(labels, "labels")
    n = len(y)
    ids, b, m = _design(block, replicate, n)
    runs = len(ids)
    decisions = {k: _vector(p, k, n) for k, p in pred.items()}
    hits = {k: p == y for k, p in decisions.items()}
    accuracy = {k: float(a.mean()) for k, a in hits.items()}
    names = [k for k in decisions if k != "profile"]
    diffs = hits["profile"][:, None].astype(np.int8) - np.column_stack([hits[k] for k in names])
    totals = diffs.reshape(runs, b, m, len(names)).sum(axis=2, dtype=np.int64)
    basic = _interval(totals, n, seed)
    paired = _interval(totals[:, ::2] + totals[:, 1::2], n, seed + 1)
    by_run = (100. * totals.sum(axis=1) / (b * m)).T.tolist()
    contrasts = {}
    for j, k in enumerate(names):
        wins = int(np.count_nonzero(diffs[:, j] > 0))
        losses = int(np.count_nonzero(diffs[:, j] < 0))
        changed = int(np.count_nonzero(decisions[k] != decisions["profile"]))
        contrasts[k] = dict(delta_pp=100. * (wins - losses) / n, ci95_pp=basic[j],
                            paired2_ci95_pp=paired[j], by_replicate_pp=by_run[j],
                            wins=wins, losses=losses, changed=changed,
                            wrong_to_wrong=changed - wins - losses)
    design = dict(rows=n, replicates=runs, replicate_ids=ids, blocks_per_replicate=b,
                  rows_per_block=m, resamples=RESAMPLES, seed=seed)
    return dict(accuracy=accuracy, contrasts=contrasts, design=design)


def _matrix(x, name):
    a = np.asarray(x)
    if a.ndim != 2 or not a.size or a.dtype.kind not in "fiu" or not np.isfinite(a).all():
        raise ValueError(f"{name} must be a nonempty finite real score matrix")
    return a.astype(np.float64, copy=False)


def _errors(reference, measured):
    error = measured - reference
    magnitude = np.abs(error)
    peak = magnitude.max(axis=1)
    nz = peak > 0.
    # Row-wise scaling avoids underflow of squared norms for tiny differences.
    common = concentration = None
    if nz.any():
        scaled = error[nz] / peak[nz, None]
        energy = np.einsum("ij,ij->i", scaled, scaled)
        cosine = np.abs(scaled.sum(axis=1)) / np.sqrt(error.shape[1] * energy)
        common = float(np.minimum(1., cosine).mean())
        concentration = float((1. / energy).mean())
    counts = (magnitude > .25).sum(axis=1)
    scale = peak.max()
    normalized = magnitude / scale if scale else magnitude
    return dict(
        mae=float(scale * normalized.mean()),
        rmse=float(scale * np.sqrt((normalized ** 2).mean())),
        sum_gate_rate=float((np.abs(measured.sum(axis=1)) > .1).mean()),
        peak_rows=int(np.count_nonzero(counts)),
        peak_rate=float((counts > 0).mean()),
        peaks_total=int(counts.sum()),
        peak_count_histogram=np.bincount(counts, minlength=error.shape[1] + 1).tolist(),
        zero_error_rows=int(np.count_nonzero(~nz)),
        mean_abs_common_cosine=common,
        mean_peak_energy_fraction=concentration,
        clean_agreement=float((measured.argmax(axis=1) == reference.argmax(axis=1)).mean()),
    )


def diagnostics(clean, received, corrected):
    """Compare both measured and repaired scores with the clean teacher.

    MAE and RMSE pool all coordinates. sum_gate_rate uses absolute row sums of
    the scores, not errors. Peak counts count coordinates with |error| > 0.25
    per row. The length d+1 histogram starts at zero peaks. peak_rows and
    peak_rate count rows with at least one such peak. For each nonzero error
    vector e the angular and concentration statistics are |sum e|/(sqrt(d)||e||)
    and max(e_i^2)/sum(e_i^2). Their row means are null if all errors are zero.
    clean_agreement measures agreement with the first maximal score column.
    """
    z = _matrix(clean, "clean")
    x = _matrix(received, "received")
    u = _matrix(corrected, "corrected")
    if x.shape != z.shape or u.shape != z.shape:
        raise ValueError("All score matrices must have the same shape")
    with np.errstate(over="raise", invalid="raise"):
        return dict(rows=len(z), classes=z.shape[1],
                    received=_errors(z, x), corrected=_errors(z, u))
