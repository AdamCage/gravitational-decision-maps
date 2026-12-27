"""Second study. Apply the same registered margins to V2 with a separate rate gate."""
import numpy as np
from physical_study.audit import _require
from . import metrics, retest, scoring


def score(data, runs, y):
    p = runs[0]["panel"]
    names = (*retest.ex.METHODS,*retest.BUDGET)
    y = np.asarray(y)
    states = data["states"]
    _require(y.dtype.kind in "iu" and y.shape == data["ids"].shape
             and y.min() >= 0 and y.max() < runs[0]["d"], "Bad test labels")
    preds = {k:data["pred/"+k] for k in names}
    acc = {k:float((v == y).mean()) for k,v in preds.items()}
    counters = {}
    diagnostics = {}
    alarms = {}
    for k in (*retest.ex.POLICIES,*retest.BUDGET):
        modes = data["mode/"+k]
        counters[k] = dict(modes=scoring._counts(modes),
            switches=int(np.count_nonzero(modes[:,1:] != modes[:,:-1])))
    for k in (*retest.ex.DETECTORS,*retest.BUDGET):
        mask = data["struct/"+k][:,:,3] == 1 if k in retest.BUDGET else data["diag/"+k][:,:,1] <= .05
        alarms[k] = mask
        diagnostics[k] = metrics.detection(states, mask)
        diagnostics[k]["transitions"] = metrics.transitions((states != 0).astype(int), mask.astype(int))
    subgroups = {}
    for j in np.unique(states):
        idx = states == j
        subgroups[str(j)] = dict(windows=int(idx.sum()), frames=int(idx.sum()*y.shape[-1]),
            accuracy={k:float((v[idx] == y[idx]).mean()) for k,v in preds.items()},
            alarms={k:int(a[idx].sum()) for k,a in alarms.items()},
            modes=scoring._counts(data["mode/v2"][idx]))
    contrasts = {k:metrics.compare(preds["v2"], preds[k], y) for k in names if k != "v2"}
    clean_loss = int((data["clean"] == y).sum()) - int((data["clean_v2"] == y).sum())
    size = max(r["parameter_bytes"] for r in runs)
    errors = {}
    for k in names:
        mae, mse = data["error/"+k].mean(axis=(0,1))
        errors[k] = dict(mae=float(mae),rmse=float(np.sqrt(mse)))
    budget = {k:0 if k in retest.ex.FIXED else int(k[-1]) if k.startswith("probe")
              else retest.BUDGET.get(k,8) for k in names}
    averages = {k:a*y.shape[-1]/(y.shape[-1]+budget[k]) for k,a in acc.items()}
    result = dict(panel=p, source=runs[0]["source"], frames=y.size, repeats=len(runs),
                  windows=int(states.size), payload=y.shape[-1], accuracy=acc, errors=errors,
                  clean_accuracy=float((data["clean"] == y).mean()), clean_loss_pp=100*clean_loss/y.size,
                  parameter_bytes=size, reference_table_bytes=128*runs[0]["d"]*8,
                  probes_per_window=budget, correct_per_transmission=averages,
                  policies=counters, detection=diagnostics, contrasts=contrasts, subgroups=subgroups,
                  coupled=[r["coupled"] for r in runs])
    if p in ("main","meter"):
        d = diagnostics["v2"]
        detect = dict(sensitivity=d["sensitivity"] >= .85, false_alarm=d["false_alarm_rate"] <= .10,
                      episodes=d["within_two_rate"] >= .85)
        gates = {k:scoring._gate(contrasts[k],y.size,2) for k in retest.MODES}
        gates.update(clean=1000*clean_loss <= 3*y.size, memory=size <= 2*1024**2)
        if p == "main":
            g = subgroups["1"]
            detect["rewiring"] = 5*g["alarms"]["v2"] >= 4*g["windows"]
            idx = states == 4
            lost = int((preds["raw"][idx] == y[idx]).sum())-int((preds["v2"][idx] == y[idx]).sum())
            gates["weak"] = 200*lost <= y[idx].size
        rules = {k:scoring._gate(contrasts[k],y.size,1) for k in ("teacher","mae","energy","switch")}
        result["checks"] = dict(detection=detect,fixed=gates,selectors=rules)
        result["passed"] = {k:all(v.values()) for k,v in result["checks"].items()}
    if p in ("null","rate"):
        result["specificity_passed"] = diagnostics["v2"]["false_alarm_rate"] <= .10
    return result


def combined(results):
    groups = {}
    for family, src, suffix in (("simulation",retest.INPUTS,"main"),
                                 ("measurement",retest.meter.SOURCES,"meter")):
        tasks = {s:dict(results[s+"_"+suffix]["passed"]) for s in src}
        if family == "simulation":
            for s,row in tasks.items():
                row["specificity"] = all(results[s+"_"+p]["specificity_passed"] for p in ("null","rate"))
                row["structural"] = row["specificity"] and row["detection"]
        groups[family] = dict(tasks=tasks,
            passed={k:all(row[k] for row in tasks.values()) for k in next(iter(tasks.values()))})
    return groups
