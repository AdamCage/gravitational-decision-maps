"""Replay archived probe choices against the fully recorded H2D transfers.

payload_bytes and all_probe_bytes count lengths requested during acquisition.
probe_bytes is counterfactual for each policy, keeping just its chosen prefix
in each original window. Shorter requests were never run on the device.
This accounting holds later windows fixed and cannot establish the effect
of changed pacing on timings, latency or accuracy. It excludes calibration,
diagnostics, feedback and bus overhead. No labels, fitting or GPU calls.
"""
from pathlib import Path

import numpy as np

from drift_study import experiment
from physical_study.audit import _require
from . import design, meter, routing, scoring


SHAPE = (len(meter.SEEDS), meter.WINDOWS)


def _requests(data):
    costs = {}
    for name in routing.NAMES:
        a = np.asarray(data.get("cost/"+name))
        _require(a.shape == SHAPE and a.dtype.kind in "iu" and np.isin(a, design.BUDGETS).all(),
                 f"Invalid probe count for {name}")
        if name in scoring.FIXED:
            _require((a == scoring.FIXED[name]).all(), f"Wrong fixed budget for {name}")
        if name.startswith("global"):
            _require((a == a[:, :1]).all(), f"Nonconstant global budget for {name}")
        costs[name] = a
    return costs


def _window_bytes(row):
    """Sum integer byte requests after coordinate-wise rounding, before aggregation."""
    payload = row["z"][meter.CAL:].reshape(meter.WINDOWS, meter.PAYLOAD, -1)
    sizes = np.empty(meter.WINDOWS, dtype=np.int64)
    prefix = np.zeros((meter.WINDOWS, meter.PROBES+1), dtype=np.int64)
    for w, state in enumerate(row["states"]):
        scale = meter.KIB[state]
        sizes[w] = meter.timing.encode(payload[w], scale).sum(dtype=np.int64)
        requests = meter.timing.encode(row["probe_z"][w], scale)
        prefix[w, 1:] = requests.sum(axis=1, dtype=np.int64).cumsum()
    log = row["metadata"]["cost"]
    _require(int(sizes.sum()) == log["payload"]["bytes"], "Logged payload bytes differ")
    _require(int(prefix[:, -1].sum()) == log["probes"]["bytes"], "Logged probe bytes differ")
    return sizes, prefix


def _panel(source, records, decisions):
    data, logs = experiment.read(decisions, source+"_meter")
    ids, states = np.asarray(data.get("ids")), np.asarray(data.get("states"))
    _require(ids.shape == SHAPE+(meter.PAYLOAD,) and ids.dtype.kind in "iu", "Invalid decision IDs")
    _require(states.shape == SHAPE and states.dtype.kind in "iu", "Invalid decision states")
    costs = _requests(data)
    payload, probes = 0, 0
    selected = dict.fromkeys(routing.NAMES, 0)
    windows = np.arange(meter.WINDOWS)
    rows = meter.runs(source, records)
    for i, row, log in zip(range(SHAPE[0]), rows, logs, strict=True):
        _require(row["rep"] == log["rep"] == i and log["source"] == source
                 and log["panel"] == "meter" and log["record"] == row["metadata"]["sha256"],
                 "Decision and acquisition records differ")
        _require(np.array_equal(ids[i].ravel(), row["ids"]), "Wrong payload ID order")
        _require(np.array_equal(states[i], row["states"]), "Wrong window states")
        sizes, prefix = _window_bytes(row)
        payload += int(sizes.sum())
        probes += int(prefix[:, -1].sum())
        for name, count in costs.items():
            selected[name] += int(prefix[windows, count[i]].sum())
    return dict(payload_bytes=payload, all_probe_bytes=probes, probe_bytes=selected)


def report(records, decisions):
    """Return recorded totals and hypothetical probe bytes for each meter panel."""
    return {s+"_meter": _panel(s, Path(records), Path(decisions)) for s in design.PHYSICAL}
