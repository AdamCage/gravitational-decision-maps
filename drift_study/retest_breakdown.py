"""Exploratory analysis after unblinding. No new selector is trained or evaluated."""
from pathlib import Path

import numpy as np

from physical_study.audit import _equal, _require
from . import lock, retest as rt, retest_outcomes as ro, sources, table

FILE = Path(__file__).with_name("retest_breakdown.json")


def inputs(tag):
    a, runs = rt.ex.read(rt.DEST,tag)
    s = runs[0]["source"]
    if s == "external":
        with np.load(ro.OUTPUT/"targets.npz",allow_pickle=False) as t:
            y = t["labels"].reshape(a["ids"].shape)
            _require(np.array_equal(a["ids"],t["ids"].reshape(y.shape)), "ID order")
    else:
        y = sources.test_targets(s,a["ids"])
    return a,y


def ceiling(fixed, chosen, n):
    """Counts of correct decisions for each window and the same three possible actions."""
    _require(fixed.ndim == 3 and fixed.shape[-1] == 3 and fixed.shape[:-1] == chosen.shape,
             "Need three actions per window")
    _require(n > 0 and ((fixed >= 0) & (fixed <= n)).all() and
             (fixed == chosen[...,None]).any(axis=2).all(), "Bad correct counts")
    best = int(fixed.sum(axis=(0,1)).max())
    ideal = int(fixed.max(axis=2).sum())
    _require(best > 0, "Undefined break-even with zero correct predictions")
    return dict(correct_fixed=best, correct_ideal=ideal, correct_v2=int(chosen.sum()),
                frames=chosen.size*n, optimal_windows=int((chosen==fixed.max(axis=2)).sum()),
                break_even_probes=n*(ideal-best)/best,
                ideal_per_100=100*ideal/(chosen.size*(n+8)), fixed_per_100=100*best/(chosen.size*n))


def report():
    primary, lag = {}, {}
    for tag in table.PRIMARY:
        data, y = inputs(tag)
        counts = {k:(data["pred/"+k] == y).sum(axis=2)
                  for k in (*rt.MODES,"v2","switch","mae")}
        modes = data["mode/v2"]
        fixed = np.stack([counts[k] for k in rt.MODES],axis=-1)
        states = {}
        for j in np.unique(data["states"]):
            mask = data["states"] == j
            states[str(j)] = {k:int((counts["v2"]-v)[mask].sum()) for k,v in counts.items() if k != "v2"}
        primary[tag] = dict(by_state_net_correct=states, ceiling=ceiling(fixed,counts["v2"],y.shape[2]),
            different_windows={k:int((modes!=data["mode/"+k]).sum()) for k in ("mae","switch")})
    for s in table.TASKS:
        a,y = inputs(s+"_lag")
        lag[s] = {k:(a["pred/"+k]==y).reshape(-1,2,20).mean(axis=(0,2)).tolist()
                  for k in ("v2","switch","full","context","mae")}
    return dict(primary=primary,lag_halves=lag)


if __name__ == "__main__":
    if not FILE.exists():
        lock.write_json(FILE,report())
    _equal(report(),lock.read(FILE),"Retest decomposition")
    print("Verified five ceilings and three within-window comparisons")
