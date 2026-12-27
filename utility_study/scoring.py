"""Post-lock scoring of one utility-study panel. No model fits or file access."""

from collections.abc import Mapping

import numpy as np

from . import design, metrics


MODES = ("full", "context", "raw")
BUDGETS = design.BUDGETS
RULES = ("v2", "mae", "teacher")
FIXED = {name: 0 for name in MODES}
FIXED.update({f"{name}_{b}": b for name in RULES for b in (1, 8)})
FIXED.update({f"b{b}": b for b in BUDGETS})
PRIMARY = "active" + str(design.PRICES.index(design.PRIMARY))
NAMES = (*FIXED, *(kind+str(i) for kind in ("active", "global") for i in range(len(design.PRICES))))
SHAPE = (5, 16)


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _indices(data, name, shape):
    a = np.asarray(data.get(name))
    _require(a.shape == shape and a.dtype.kind in "iu" and (a >= 0).all(),
             f"{name}: expected nonnegative integer array of shape {shape}")
    return a


def _forecasts(data, name, shape):
    a = np.asarray(data.get(name))
    _require(a.shape == shape and a.dtype.kind in "fiu" and np.isfinite(a).all()
             and (a >= -1.-1e-12).all() and (a <= 1.+1e-12).all(), f"Invalid {name} forecasts")
    return a.astype(np.float64, copy=False)


def _counts(a, options):
    return [int(np.count_nonzero(a == v)) for v in options]


def _diagnostics(mode, cost, baseline, hits, values, gains, mean_gain, n):
    """Diagnose the recorded budget, irrespective of which action was taken."""
    row = np.arange(len(mode))
    budget = np.searchsorted(BUDGETS, cost)
    effects = (hits-hits[:, :1])/n
    estimated = gains[row, budget]
    action_mse = {}
    for j in (1, 2):
        target = effects[:, j]
        action_mse[MODES[j]] = dict(
            mse=float(np.mean((estimated[:, j]-target)**2)),
            constant_mse=float(np.mean((mean_gain[:, j]-target)**2)),
        )
    predicted = values[row, budget]
    realized = (hits[row, mode]-hits[row, baseline])/n

    def bias(mask):
        count = int(mask.sum())
        if not count:
            return dict(windows=0, predicted_pp=None, realized_pp=None, bias_pp=None)
        return dict(windows=count, predicted_pp=float(100*predicted[mask].mean()),
                    realized_pp=float(100*realized[mask].mean()),
                    bias_pp=float(100*(predicted[mask]-realized[mask]).mean()))

    return dict(action_mse=action_mse, purchase=dict(all=bias(cost >= 0), paid=bias(cost > 0)))


def score(data, y):
    """Return one JSON-compatible report, with all deployed decisions taken as given.

    Input shapes share five repeats and 16 windows. y has n integer classes per
    window. pred has (3, n) in full/context/raw order. values, gains and
    mean_gain have (5,), (5,3), (3,) in budget order 0,1,2,4,8. mode/name and
    cost/name contain an action index and the actual number of probes. states
    contains evaluator-only integer IDs. The caller authenticates all inputs.

    frames, payload, windows, classes_present are counts. summary[name] has
    correct, probes, accuracy, throughput, balanced_accuracy (rates in [0,1]),
    modes and budgets (window counts in the orders above). Balanced accuracy
    averages recalls only over labels represented in this panel.
    contrasts[name] compares active3 to name at the primary price (excluding
    active3 itself). prices[i] has price, utility (active{i} net points per
    100 payloads), diagnostics and contrasts against full, context, raw, b0,
    global{i}, active0. equal_budget[str(b)][name] compares b1 or b8 to the
    corresponding v2, teacher and mae selectors. All contrasts use metrics.compare.

    diagnostics is also reported at the primary price. action_mse[context/ raw]
    has mse and constant_mse in squared fractions, using the active budget.
    purchase[all/paid] has windows, predicted_pp, realized_pp, bias_pp before
    charges versus b0. Bias is prediction minus realization. Empty paid groups
    get null rates. by_state[str(id)] has windows, frames, accuracy, probes,
    utility (all methods repriced at primary), modes, budgets and diagnostics
    (last three for active3). oracle has correct, accuracy, utility_pp and modes
    for a cost-free hindsight choice of one action per window, ties in mode order.
    """
    _require(isinstance(data, Mapping), "Expected a mapping of recorded decisions")
    y = np.asarray(y)
    _require(y.ndim == 3 and y.shape[:2] == SHAPE and y.shape[2] > 0
             and y.dtype.kind in "iu" and (y >= 0).all(), "Expected nonnegative labels (5,16,n)")
    y = y.astype(np.uint64, copy=False)
    n = y.shape[-1]
    states = _indices(data, "states", SHAPE)
    pred = _indices(data, "pred", SHAPE+(3, n)).astype(np.uint64, copy=False)
    values = _forecasts(data, "values", SHAPE+(5,))
    gains = _forecasts(data, "gains", SHAPE+(5, 3))
    mean_gain = _forecasts(data, "mean_gain", SHAPE+(3,))
    _require((values[..., 0] == 0).all() and (gains[..., 0] == 0).all()
             and (mean_gain[..., 0] == 0).all(), "Nonzero forecast for its own baseline")

    modes, costs, answers, summary = {}, {}, {}, {}
    hits = (pred == y[:, :, None, :]).sum(axis=-1, dtype=np.int64)
    rows, cols = np.indices(SHAPE)
    labels, inverse, support = np.unique(y.ravel(), return_inverse=True, return_counts=True)
    for name in NAMES:
        mode = modes[name] = _indices(data, "mode/"+name, SHAPE)
        cost = costs[name] = _indices(data, "cost/"+name, SHAPE)
        _require((mode < len(MODES)).all() and np.isin(cost, BUDGETS).all(),
                 f"{name}: invalid action or probe budget")
        if name in FIXED:
            _require((cost == FIXED[name]).all(), f"{name}: wrong fixed budget")
        if name in MODES:
            _require((mode == MODES.index(name)).all(), f"{name}: wrong fixed action")
        decision = answers[name] = pred[rows, cols, mode]
        ok = (decision == y).ravel()
        per_label = np.bincount(inverse[ok], minlength=len(labels))
        correct = int(ok.sum())
        probes = int(cost.sum())
        summary[name] = dict(correct=correct, probes=probes, accuracy=correct/y.size,
                             throughput=correct/(y.size+probes),
                             balanced_accuracy=float(np.mean(per_label/support)),
                             modes=_counts(mode, range(3)), budgets=_counts(cost, BUDGETS))

    def contrast(a, b, price):
        return metrics.compare(answers[a], answers[b], y, costs[a], costs[b], price)

    def diagnostics(name, mask):
        return _diagnostics(modes[name][mask], costs[name][mask], modes["b0"][mask], hits[mask],
                            values[mask], gains[mask], mean_gain[mask], n)

    contrasts = {name: contrast(PRIMARY, name, design.PRIMARY) for name in NAMES if name != PRIMARY}
    prices = []
    for i, price in enumerate(design.PRICES):
        name = f"active{i}"
        row = summary[name]
        references = (*MODES, "b0", f"global{i}", "active0")
        prices.append(dict(
            price=price, utility=100.*(row["correct"]-price*row["probes"])/y.size,
            contrasts={other: contrast(name, other, price) for other in references},
            diagnostics=diagnostics(name, np.ones(SHAPE, dtype=bool)),
        ))
    equal_budget = {str(b): {f"{rule}_{b}": contrast(f"b{b}", f"{rule}_{b}", design.PRIMARY)
                             for rule in RULES} for b in (1, 8)}

    groups = {}
    for code in np.unique(states):
        mask = states == code
        frames = int(mask.sum())*n
        correct = {k: int((a[mask] == y[mask]).sum()) for k, a in answers.items()}
        probes = {k: int(q[mask].sum()) for k, q in costs.items()}
        groups[str(code)] = dict(
            windows=int(mask.sum()), frames=frames, probes=probes,
            accuracy={k: count/frames for k, count in correct.items()},
            utility={k: 100.*(count-design.PRIMARY*probes[k])/frames for k, count in correct.items()},
            modes=_counts(modes[PRIMARY][mask], range(3)),
            budgets=_counts(costs[PRIMARY][mask], BUDGETS), diagnostics=diagnostics(PRIMARY, mask),
        )
    best = int(hits.max(axis=-1).sum())
    oracle = dict(correct=best, accuracy=best/y.size, utility_pp=100.*best/y.size,
                  modes=_counts(hits.argmax(axis=-1), range(3)))
    return dict(frames=y.size, payload=n, windows=states.size, classes_present=len(labels),
                summary=summary, contrasts=contrasts, prices=prices, equal_budget=equal_budget,
                diagnostics=prices[design.PRICES.index(design.PRIMARY)]["diagnostics"],
                by_state=groups, oracle=oracle)
