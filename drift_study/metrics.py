"""Model-independent detection, exact state transitions and paired routing effects."""
import numpy as np


DRAWS = 10_000
WINDOW_SEED = 810211
PAIR_SEED = 810212


def _indices(values, name, ndim, shape=None):
    a = np.asarray(values)
    if (a.ndim != ndim or not a.size or a.dtype.kind not in "iu" or a.min() < 0
            or int(a.max()) > np.iinfo(np.int64).max or (shape is not None and a.shape != shape)):
        raise ValueError(f"{name} must be an aligned {ndim}D array of nonnegative integers")
    return a.astype(np.int64, copy=False)


def _rate(n, total):
    return n / total if total else None


def _binary(target, predicted):
    tp = int(np.count_nonzero(target & predicted))
    fp = int(np.count_nonzero(~target & predicted))
    fn = int(np.count_nonzero(target & ~predicted))
    tn = int(np.count_nonzero(~target & ~predicted))
    sensitivity, specificity = _rate(tp, tp + fn), _rate(tn, tn + fp)
    balanced = None if sensitivity is None or specificity is None else (sensitivity + specificity) / 2
    return dict(sensitivity=sensitivity, false_alarm_rate=_rate(fp, fp + tn),
                specificity=specificity, balanced_accuracy=balanced,
                confusion=dict(tp=tp, fp=fp, tn=tn, fn=fn))


def _delays(spans):
    lengths = [len(span) for span in spans]
    delays = [int(span.argmax()) if span.any() else None for span in spans]
    observed = [delay for delay in delays if delay is not None]
    return dict(lengths=lengths, delays=delays, missed=len(spans) - len(observed),
                mean_delay=_rate(sum(observed), len(observed)),
                median_delay=float(np.median(observed)) if observed else None,
                within_two_rate=_rate(sum(delay < 2 for delay in observed), len(spans)))


def _detection(target, flags):
    episodes, returns = [], []
    for changed, alarm in zip(target, flags, strict=True):
        boundaries = np.flatnonzero(np.r_[True, changed[1:] != changed[:-1], True])
        for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True):
            if changed[start]:
                episodes.append(alarm[start:stop])
            elif start:
                returns.append(~alarm[start:stop])
    stats = _binary(target, flags)
    stats.update(_delays(episodes))
    stats.update({"return_" + k: v for k, v in _delays(returns).items()})
    stats.update(episodes=len(episodes), detected=len(episodes) - stats["missed"],
                 returns=len(returns))
    stats["mean_return_delay"] = stats.pop("return_mean_delay")
    stats["median_return_delay"] = stats.pop("return_median_delay")
    return stats


def detection(states, flags):
    """Pool alarm counts and episode times, retaining per-replicate summaries.

    Both inputs are (replicates, windows). Every contiguous positive-state
    span is one episode, including a positive first window. Each subsequent
    zero span is a return, even after a missed episode. An initial zero span
    is not a return. No span can cross a replicate boundary.

    Delays count windows to the first True (return: False) within the span.
    A flag already in the desired state gives delay zero. A miss is None,
    excluded from the mean and median but included in the denominator of
    within_two_rate. A one-window span has only one chance. Lengths and
    delays follow replicate and time order. Undefined rates are None.
    """
    states = _indices(states, "states", 2)
    flags = np.asarray(flags)
    if flags.shape != states.shape or flags.dtype != np.bool_:
        raise ValueError("flags must be a boolean matrix with the shape of states")
    target = states > 0
    result = _detection(target, flags)
    result["by_replicate"] = [_detection(target[i:i+1], flags[i:i+1]) for i in range(len(target))]
    return result


def _transitions(states, predicted):
    actual = states[:, 1:] != states[:, :-1]
    called = predicted[:, 1:] != predicted[:, :-1]
    correct = states == predicted
    exact = int(np.count_nonzero(actual & correct[:, 1:] & correct[:, :-1]))
    true_count, called_count = int(actual.sum()), int(called.sum())
    timing = _binary(actual, called)
    return dict(state_accuracy=float(correct.mean()), true_changes=true_count,
                predicted_changes=called_count, exact_changes=exact,
                wrong_pair=timing["confusion"]["tp"] - exact,
                exact_precision=_rate(exact, called_count), exact_recall=_rate(exact, true_count),
                exact_f1=_rate(2 * exact, true_count + called_count), timing=timing)


def transitions(states, predicted):
    """Score multiclass state estimates at adjacent within-replicate boundaries.

    timing detects any change at the right boundary. An exact transition
    additionally needs both endpoint labels, including changes between two
    positive states. A wrong pair at the right time counts against both exact
    precision and recall. There is no assumed state before the first window.
    """
    states = _indices(states, "states", 2)
    predicted = _indices(predicted, "predicted", 2, states.shape)
    result = _transitions(states, predicted)
    result["by_replicate"] = [_transitions(states[i:i+1], predicted[i:i+1])
                              for i in range(len(states))]
    return result


def _interval(net, n):
    return np.percentile(100. * net / n, [2.5, 97.5]).tolist()


def _bootstrap(windows, n, seed):
    rng = np.random.default_rng(seed)
    totals = np.zeros(DRAWS, dtype=np.int64)
    width = windows.shape[1]
    chunk = max(1, 200_000 // width)
    for run in windows:
        for start in range(0, DRAWS, chunk):
            part = totals[start:start + chunk]
            picks = rng.integers(width, size=(len(part), width))
            part += run[picks].sum(axis=1)
    return _interval(totals, n)


def compare(pred, reference, labels):
    """Paired top-1 effect of pred minus reference, in percentage points.

    Inputs have shape (1..5 replicates, even windows, payload frames).
    Resample entire windows separately within each replicate, then repeat
    with nonoverlapping pairs starting at window zero. The fits interval
    enumerates all R**R ordered samples of R whole replicates with replacement.
    The three percentile intervals describe different reweightings of the
    observed data. No model or threshold is refitted during resampling.
    """
    y = _indices(labels, "labels", 3)
    a = _indices(pred, "pred", 3, y.shape)
    b = _indices(reference, "reference", 3, y.shape)
    r, w, frames = y.shape
    if r > 5 or w % 2:
        raise ValueError("Expected up to five replicates and an even number of windows")
    diff = (a == y).astype(np.int8) - (b == y)
    wins = int(np.count_nonzero(diff > 0))
    losses = int(np.count_nonzero(diff < 0))
    changed = int(np.count_nonzero(a != b))
    windows = diff.sum(axis=2, dtype=np.int64)
    runs = windows.sum(axis=1)
    # Each ordered tuple has equal mass. Do not deduplicate equal totals.
    draws = np.zeros(1, dtype=np.int64)
    for _ in range(r):
        draws = np.add.outer(draws, runs).ravel()
    return dict(delta_pp=100. * (wins - losses) / y.size,
                ci95_pp=_bootstrap(windows, y.size, WINDOW_SEED),
                paired2_ci95_pp=_bootstrap(windows[:, ::2] + windows[:, 1::2], y.size, PAIR_SEED),
                fits_ci95_pp=_interval(draws, y.size),
                by_replicate_pp=(100. * runs / (w * frames)).tolist(),
                wins=wins, losses=losses, changed=changed,
                wrong_to_wrong=changed - wins - losses)
