"""Reconstruct one run of 24 routing policies from archived forecasts only.

The archive records all counterfactual prefixes. Budget choices are functions
of predicted values, payload length and tariff alone. A route then consults
only the scores for its chosen prefix. No fitting or test targets are used.
"""
import numpy as np

from .design import BUDGETS, PRICES, W


FIXED = ("full", "context", "raw")
RULES = ("v2", "mae", "teacher")
ENDPOINTS = (1, 8)
NAMES = (FIXED + tuple(f"{rule}_{b}" for rule in RULES for b in ENDPOINTS)
         + tuple(f"b{b}" for b in BUDGETS)
         + tuple(f"{rule}{i}" for rule in ("active", "global") for i in range(len(PRICES))))


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _array(data, key, shape, kinds="fiu"):
    try:
        a = np.asarray(data[key])
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Missing routing input {key}") from exc
    _check(a.shape == shape and a.dtype.kind in kinds and np.isfinite(a).all(),
           f"Invalid {key} array")
    return a.astype(np.float64, copy=False) if kinds == "fiu" else a


def _structural(data):
    """Reconstruct V2 and independently check both binary probe features."""
    paid = _array(data, "paid", (W, 4, 7))
    rms = _array(data, "rms", (W, 4))
    coupled = _array(data, "coupled", (1,), "b")[0]
    gain, log_rms, log_ratio = (paid[:, :, i] for i in range(3))
    _check(np.all((gain >= -2.) & (gain <= 1.)) and np.all(paid[:, :, 3:5] >= 0),
           "Invalid paid probe features")
    _check(np.all(rms >= 0.) and np.allclose(log_rms, np.log(.01 + rms), rtol=1e-12, atol=1e-12),
           "Inconsistent RMS feature")
    if coupled:
        alarm = gain < .5
        context = gain <= 0.
    else:
        alarm = (log_ratio < np.log(.25)) | (log_ratio > np.log(4.))
        context = alarm
    # Use the measured RMS itself. Exponentiating a rounded logarithm would
    # risk changing the strict threshold decision for an RMS of exactly 0.12.
    modes = np.where(alarm & (rms < .12), 2, context.astype(np.uint8))
    _check(np.array_equal(paid[:, :, 5], alarm) and np.array_equal(paid[:, :, 6], modes == 1),
           "Inconsistent V2 alarm or context flag")
    return modes


def _requests(values, n):
    """Incremental accuracy minus charge per payload frame. Smaller b wins ties."""
    fees = np.asarray(PRICES)[:, None, None] * np.asarray(BUDGETS) / n
    choices = (values[None, :, :] - fees).argmax(axis=2)
    _check(np.all(choices[1:] <= choices[:-1]), "Increasing probe demand at higher price")
    return choices


def routes(data):
    """Return mode/<name> and cost/<name> uint8 vectors for one 16-window run.

    Modes are 0 full, 1 context and 2 raw. Costs are actual probe counts,
    not tariff-weighted charges. The active/global suffix indexes design.PRICES.
    Teacher ties on hits prefer lower MAE. Final action ties use the order
    full, context, raw.
    """
    try:
        pred = np.asarray(data["pred"])
    except (KeyError, TypeError) as exc:
        raise ValueError("Missing routing input pred") from exc
    _check(pred.shape in ((W, 3, 32), (W, 3, 64)) and pred.dtype.kind in "iu"
           and pred.min() >= 0, "Invalid payload predictions")
    n = pred.shape[2]
    values = _array(data, "values", (W, 5))
    average = _array(data, "average", (5,))
    gains = _array(data, "gains", (W, 5, 3))
    for key, a in (("values", values), ("average", average), ("gains", gains)):
        _check(np.all(a[..., 0] == 0) and np.all(abs(a) <= 1.),
               f"Invalid relative {key} or baseline")
    active = _requests(values, n)
    global_ = _requests(average[None, :], n)

    structural = _structural(data)
    mae = _array(data, "mae", (W, 2, 3))
    hits = _array(data, "hits", (W, 2, 3), "iu")
    _check(np.all(mae >= 0), "Negative MAE")
    _check(np.all(hits >= 0) and np.all(hits <= np.asarray(ENDPOINTS)[None, :, None]),
           "Invalid probe hits")
    # Mask instead of negating counts, which may be archived as uint8.
    teacher = np.where(hits == hits.max(axis=2, keepdims=True), mae, np.inf).argmin(axis=2)
    rules = dict(v2=structural[:, [0, 3]], mae=mae.argmin(axis=2), teacher=teacher)

    result = {}

    def save(name, modes, costs):
        result["mode/" + name] = np.broadcast_to(modes, (W,)).astype(np.uint8)
        result["cost/" + name] = np.broadcast_to(costs, (W,)).astype(np.uint8)

    for j, name in enumerate(FIXED):
        save(name, j, 0)
    for name, decisions in rules.items():
        for col, b in enumerate(ENDPOINTS):
            save(f"{name}_{b}", decisions[:, col], b)
    for j, b in enumerate(BUDGETS):
        save(f"b{b}", gains[:, j, :].argmax(axis=1), b)
    for rule, requests in (("active", active), ("global", global_)):
        for i, index in enumerate(requests):
            scores = gains[np.arange(W), index, :]
            save(f"{rule}{i}", scores.argmax(axis=1), np.asarray(BUDGETS)[index])
    return result
