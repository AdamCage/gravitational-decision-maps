"""Independent check of a single run's recorded window decisions.

The checker consumes only summaries, never fits an estimator, and never opens
a dataset. The caller separately authenticates the fixed predictions, probe
statistics, calibration references and sampling IDs against their sources.
"""

from bisect import bisect_left
from collections.abc import Mapping

import numpy as np


_FIXED = ("full", "context", "raw")
_DETECTORS = {"switch": 8, "energy": 8, "probe1": 1, "probe2": 2, "probe4": 4}
_POLICIES = (*_DETECTORS, "teacher", "mae")
_WINDOWS = 16


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _array(data, key, shape, kind):
    a = data.get(key)
    _require(isinstance(a, np.ndarray) and a.shape == shape, f"{key}: wrong shape or missing")
    if kind == "uint8":
        valid = a.dtype == np.uint8
    elif kind == "float64":
        valid = a.dtype == np.float64
    else:
        valid = a.dtype.kind in kind
    _require(valid and np.isfinite(a).all() and (a >= 0).all(), f"{key}: invalid dtype or values")
    return a


def _references(info):
    arrays = info.get("reference")
    _require(isinstance(arrays, Mapping), "Missing reference table")
    out = {}
    for budget in (1, 2, 4, 8):
        try:
            a = np.asarray(arrays.get(str(budget)))
        except (TypeError, ValueError, OverflowError) as err:
            raise ValueError(f"Malformed reference for {budget} probes") from err
        _require(a.shape == (256//budget, 2) and a.dtype.kind in "iuf"
                 and np.isfinite(a).all() and (a[:, 1] >= 0).all()
                 and (a[:, 0] >= a[:, 1]).all(), f"Invalid reference for {budget} probes")
        out[budget] = a
    return out


def _routes(name, diag, reference):
    # The left insertion point counts values strictly smaller than the observed
    # statistic. Equal calibration scores must stay in the upper tail.
    ordered = sorted(reference[:, int(name == "energy")].tolist())
    out = []
    for i, (stat, p, rms, concentration, component) in enumerate(diag):
        _require(component in range(6) and (name != "energy" or component == 1),
                 f"diag/{name}: invalid component at {i}")
        _require(concentration <= 1, f"diag/{name}: invalid concentration at {i}")
        numerator = len(ordered) + 1 - bisect_left(ordered, float(stat))
        denominator = len(ordered) + 1
        expected = numerator / denominator
        _require(p == diag.dtype.type(expected), f"diag/{name}: incorrect rank at {i}")
        # Compare integers to avoid rounding a p-value around the boundary.
        if 20*numerator > denominator:
            mode = 0
        elif rms < diag.dtype.type(.12) or concentration >= diag.dtype.type(.68):
            mode = 2
        else:
            mode = 1
        out.append(mode)
    return np.array(out, dtype=np.uint8)


def check(data: dict, info: dict) -> None:
    """Raise ValueError on a malformed report or an inconsistent recorded action."""
    _require(isinstance(data, Mapping) and isinstance(info, Mapping), "Expected two mappings")
    d = info.get("d")
    _require(isinstance(d, (int, np.integer)) and 3 <= d <= 256, "Invalid class count")
    ids = data.get("ids")
    _require(isinstance(ids, np.ndarray) and ids.shape in ((_WINDOWS, 32), (_WINDOWS, 64)),
             "ids: expected 16 windows with 32 or 64 rows")
    _array(data, "ids", ids.shape, "iu")
    _require(np.unique(ids).size == ids.size, "ids: duplicate payload ID")
    states = _array(data, "states", (_WINDOWS,), "uint8")
    _require((states < 5).all(), "states: unknown state")
    clean = _array(data, "clean", ids.shape, "uint8")
    _require((clean < d).all(), "clean: class outside vocabulary")
    hits = _array(data, "probe_hits", (_WINDOWS, 3), "iu")
    _require((hits <= 8).all(), "probe_hits: invalid count")
    mae = _array(data, "probe_mae", (_WINDOWS, 3), "f")
    for key in data:
        if isinstance(key, str) and key.startswith(("diag/", "mode/")):
            prefix, name = key.split("/", 1)
            _require(name in (_DETECTORS if prefix == "diag" else _POLICIES),
                     f"{key}: unexpected policy field")

    refs = _references(info)
    diagnostics, routes = {}, {}
    for name, budget in _DETECTORS.items():
        diag = _array(data, "diag/"+name, (_WINDOWS, 5), "f")
        diagnostics[name] = diag
        routes[name] = _routes(name, diag, refs[budget])
    full, energy = diagnostics["switch"], diagnostics["energy"]
    _require(np.array_equal(full[:, 2:4], energy[:, 2:4]), "Different 8-probe RMS or concentration")
    _require((full[:, 0] >= energy[:, 0]).all()
             and ((full[:, 4] != 1) | (full[:, 0] == energy[:, 0])).all()
             and ((full[:, 0] != energy[:, 0]) | (full[:, 4] <= 1)).all(),
             "Inconsistent maximum and energy statistics")
    routes["teacher"] = np.array([
        min(range(3), key=lambda j: (-int(h[j]), e[j], j))
        for h, e in zip(hits, mae, strict=True)
    ], dtype=np.uint8)
    routes["mae"] = np.array([min(range(3), key=lambda j: (e[j], j)) for e in mae], dtype=np.uint8)

    predictions, errors = {}, {}
    for name in (*_FIXED, "sparse", "neural", *_POLICIES):
        pred = _array(data, "pred/"+name, ids.shape, "uint8")
        _require((pred < d).all(), f"pred/{name}: class outside vocabulary")
        predictions[name] = pred
        errors[name] = _array(data, "error/"+name, (_WINDOWS, 2), "float64")

    for name, expected in routes.items():
        mode = _array(data, "mode/"+name, (_WINDOWS,), "uint8")
        _require(np.array_equal(mode, expected), f"mode/{name}: wrong policy choice")
        for i, j in enumerate(expected):
            selected = _FIXED[j]
            _require(np.array_equal(predictions[name][i], predictions[selected][i]),
                     f"pred/{name}: inconsistent with {selected} at window {i}")
            _require(np.array_equal(errors[name][i], errors[selected][i]),
                     f"error/{name}: inconsistent with {selected} at window {i}")
