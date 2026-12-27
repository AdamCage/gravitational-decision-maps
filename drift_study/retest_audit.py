"""Audit both recorded policies without access to fitted estimators or payload labels."""

from collections.abc import Mapping

import numpy as np

from . import audit
from .audit import _array, _require


_WINDOWS = 16
_STRUCTURAL = {"v2": "switch", "v2_1": "probe1", "v2_2": "probe2", "v2_4": "probe4"}


def _original(data, info):
    """Reuse the original rank test with the retest's unmodified window sizes."""
    hits = _array(data, "probe_hits", (_WINDOWS, 3), "iu")
    mae = _array(data, "probe_mae", (_WINDOWS, 3), "f")
    _require((hits <= 8).all(), "probe_hits: invalid count")
    refs = audit._references(info)
    routes = {}
    diagnostics = {}
    for name, budget in audit._DETECTORS.items():
        diag = _array(data, "diag/"+name, (_WINDOWS, 5), "f")
        diagnostics[name] = diag
        routes[name] = audit._routes(name, diag, refs[budget])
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
    return routes


def _structural(data, info, d):
    count = info.get("coupled")
    reference = info.get("reference_rms")
    _require(isinstance(count, (int, np.integer)) and not isinstance(count, bool)
             and 0 <= count <= d, "Invalid number of coupled directions")
    _require(isinstance(reference, (float, np.floating)) and np.isfinite(reference)
             and reference >= 0., "Invalid reference_rms")
    use_gain = int(count) >= (int(d)+1)//2
    routes = {}
    for name, original in _STRUCTURAL.items():
        key = "struct/"+name
        table = data.get(key)
        # Gain may be negative, unlike the diagnostics in the first version.
        _require(isinstance(table, np.ndarray) and table.shape == (_WINDOWS, 4)
                 and table.dtype == np.float64 and np.isfinite(table).all(), f"Invalid {key}")
        gain, ratio, level, flags = table.T
        _require(np.array_equal(level, data["diag/"+original][:, 2]), f"{key}: different probe RMS")
        expected = (level+.10)/(float(reference)+.10)
        _require(np.array_equal(ratio, expected), f"{key}: incorrect scale ratio")
        if use_gain:
            alarm = gain < .5
            # A positive but weak gain can raise an alarm and still retain full.
            context = gain <= 0.
        else:
            alarm = (expected < .25) | (expected > 4.)
            context = alarm
        _require(np.array_equal(flags, alarm.astype(float)), f"{key}: incorrect alarm")
        modes = context.astype(np.uint8)
        modes[alarm & (level < .12)] = 2
        routes[name] = modes
    return routes


def check(data: dict, info: dict) -> None:
    """Raise ValueError on an invalid 16-window retest summary or decision."""
    _require(isinstance(data, Mapping) and isinstance(info, Mapping), "Expected two mappings")
    d = info.get("d")
    _require(isinstance(d, (int, np.integer)) and 3 <= d <= 256, "Invalid class count")
    ids = data.get("ids")
    _require(isinstance(ids, np.ndarray) and ids.shape in ((_WINDOWS, 32), (_WINDOWS, 40)),
             "ids: expected 16 windows with 32 or 40 rows")
    _array(data, "ids", ids.shape, "iu")
    _require(np.unique(ids).size == ids.size, "ids: duplicate payload ID")
    states = _array(data, "states", (_WINDOWS,), "uint8")
    _require((states < 5).all(), "states: unknown state")
    clean = _array(data, "clean", ids.shape, "uint8")
    _require((clean < d).all(), "clean: class outside vocabulary")

    routes = _original(data, info)
    routes.update(_structural(data, info, d))
    allowed = {"diag": audit._DETECTORS, "mode": routes, "struct": _STRUCTURAL}
    for key in data:
        if isinstance(key, str):
            prefix, sep, name = key.partition("/")
            if sep and prefix in allowed:
                _require(name in allowed[prefix], f"{key}: unexpected policy field")

    for name in (*audit._FIXED, "sparse", "neural", *routes):
        pred = _array(data, "pred/"+name, ids.shape, "uint8")
        _require((pred < d).all(), f"pred/{name}: class outside vocabulary")
        _array(data, "error/"+name, (_WINDOWS, 2), "float64")
    for name, expected in routes.items():
        mode = _array(data, "mode/"+name, (_WINDOWS,), "uint8")
        _require(np.array_equal(mode, expected), f"mode/{name}: wrong policy choice")
        for i, index in enumerate(expected):
            selected = audit._FIXED[index]
            for prefix in ("pred/", "error/"):
                _require(np.array_equal(data[prefix+name][i], data[prefix+selected][i]),
                         f"{prefix}{name}: inconsistent with {selected} at window {i}")
