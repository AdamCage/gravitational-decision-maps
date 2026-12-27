"""Apply DESIGN.md to committed decisions. Requires aligned test targets."""
import numpy as np

from physical_study.audit import _require
from . import experiment as ex, metrics


def _counts(a):
    return {mode: int((a == j).sum()) for j,mode in enumerate(ex.MODES)}


def _gate(c, n, half_points):
    return bool(200*(c["wins"]-c["losses"]) >= half_points*n and
                c["ci95_pp"][0] > 0 and c["paired2_ci95_pp"][0] > 0)


def score(data, runs, y):
    p = runs[0]["panel"]
    primary = p in ("main", "meter")
    y = np.asarray(y)
    states = data["states"]
    _require(y.dtype.kind in "iu" and y.shape == data["ids"].shape
             and y.min() >= 0 and y.max() < runs[0]["d"], "Label alignment")
    preds = {k: data["pred/"+k] for k in ex.METHODS}
    hits = {k: a == y for k,a in preds.items()}
    accuracy = {k: float(a.mean()) for k,a in hits.items()}
    n = y.size
    clean_loss = int((data["clean"] == y).sum()) - int((data["clean_switch"] == y).sum())
    size = max(r["parameter_bytes"] for r in runs)
    policies = {}
    diagnostics = {}
    for k in ex.POLICIES:
        a = data["mode/"+k]
        count = np.count_nonzero(a[:, 1:] != a[:, :-1], axis=1)
        policies[k] = dict(modes=_counts(a), switches=int(count.sum()),
                           by_replicate=count.tolist())
    for k in ex.DETECTORS:
        a = data["diag/"+k][:,:,1] <= .05
        diagnostics[k] = metrics.detection(states, a)
        diagnostics[k]["transitions"] = metrics.transitions((states != 0).astype(int), a.astype(int))
    subgroups = {}
    for j in np.unique(states):
        mask = states == j
        subgroups[str(j)] = dict(windows=int(mask.sum()), frames=int(mask.sum()*y.shape[-1]),
            accuracy={k:float(h[mask].mean()) for k,h in hits.items()},
            alarms={k:int(np.count_nonzero(data["diag/"+k][:,:,1][mask] <= .05))
                    for k in ex.DETECTORS}, modes=_counts(data["mode/switch"][mask]))
    errors = {}
    for k in ex.METHODS:
        mae, mse = data["error/"+k].mean(axis=(0,1))
        errors[k] = dict(mae=float(mae), rmse=float(np.sqrt(mse)))
    contrasts = {k:metrics.compare(preds["switch"], preds[k], y)
                 for k in ex.METHODS if k != "switch"}
    # Throughput proxy counts 1 correct answer on a payload and 0 on a probe.
    # No time model, no credit for a shared probe across parallel tasks.
    budget = {k: 0 if k in ex.FIXED else int(k[-1]) if k.startswith("probe") else 8
              for k in ex.METHODS}
    yield_rate = {k: a*y.shape[-1]/(y.shape[-1]+budget[k]) for k,a in accuracy.items()}
    result = dict(panel=p, source=runs[0]["source"], frames=n, repeats=len(runs),
                  windows=int(states.size), payload=y.shape[-1], accuracy=accuracy,
                  clean_accuracy=float((data["clean"] == y).mean()), clean_loss_pp=100*clean_loss/n,
                  parameter_bytes=size, reference_table_bytes=128*runs[0]["d"]*8,
                  probes_per_window=budget, correct_per_transmission=yield_rate,
                  policies=policies, detection=diagnostics, contrasts=contrasts,
                  subgroups=subgroups, errors=errors,
                  switch_by_repeat=hits["switch"].mean(axis=(1,2)).tolist())
    if primary:
        info = diagnostics["switch"]
        detect = dict(sensitivity=info["sensitivity"] >= .85,
                      false_alarm=info["false_alarm_rate"] <= .10,
                      episodes=info["within_two_rate"] >= .85)
        fixed = {k:_gate(contrasts[k], n, 2) for k in ex.MODES}
        fixed.update(clean=1000*clean_loss <= 3*n, memory=size <= 2*1024**2)
        if p == "main":
            changed = subgroups["1"]
            detect["rewiring"] = 5*changed["alarms"]["switch"] >= 4*changed["windows"]
            weak = states == 4
            lost = int(hits["raw"][weak].sum()) - int(hits["switch"][weak].sum())
            fixed["weak"] = 200*lost <= hits["raw"][weak].size
        rules = {k:_gate(contrasts[k], n, 1) for k in ("teacher","mae","energy")}
        result["checks"] = dict(detection=detect, fixed=fixed, selectors=rules)
        result["passed"] = {k:all(v.values()) for k,v in result["checks"].items()}
    if p == "lag":
        half = y.shape[-1]//2
        edges = np.zeros_like(states, dtype=bool)
        edges[:,1:] = states[:,1:] != states[:,:-1]
        result["boundary_windows"] = int(edges.sum())
        result["boundary_accuracy"] = {k:[float(h[edges][:,:half].mean()), float(h[edges][:,half:].mean())]
                                       for k,h in hits.items()}
    return result
