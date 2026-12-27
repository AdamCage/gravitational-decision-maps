"""Descriptive post-lock CPU comparison on repeat zero of the retest."""
import argparse
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from adaptive_study.latency import _single_cpu
from gdm_estimators.structural import StructuralChannelSwitch
from physical_study.audit import _equal, _require
from . import latency, lock, retest as rt, retest_outcomes as ro, table

FILE = Path(__file__).with_name("retest_latency.json")
SEED = 763193
GROUPS = ("v2","mae","full")
PASSES = 3


def schedule(i):
    rng = np.random.default_rng(SEED+i)
    return [[rng.permutation(GROUPS).tolist() for _ in range(rt.W)] for _ in range(PASSES+1)]


def _fit(tag, records):
    s,p = rt.roster()[tag]
    archive, runs = rt.ex.read(rt.DEST,tag)
    data = {k:v[0] for k,v in archive.items()}
    if p == "meter":
        row = next(rt.meter.runs(s,records))
        _equal(runs[0]["record"],row["metadata"],"GPU measurement")
    else:
        original = rt.source_data(s)
        row = {k:original[k][0] for k in ("z","ids")}
    z = row["z"]
    x, panels = rt.inputs(s,0,row)
    ro._replay_probes(data,runs[0],x,z,panels[p])
    _require(np.array_equal(data["ids"].ravel(),row["ids"]), "Payload order")
    model = StructuralChannelSwitch(random_state=runs[0]["seed"])
    model.fit(x[:rt.FIT], z[:rt.FIT], validation=(x[rt.FIT:],z[rt.FIT:rt.CAL]))
    _equal(runs[0]["side_sha256"],rt.feature_digest(model.full_.context_.bank),"Fitted matrix")
    return model, panels[p], data


def _sweep(model, panel, archived, order):
    values = {k:[] for k in GROUPS}
    for sweep,groups in enumerate(order):
        model.reset()
        for i, sequence in enumerate(groups):
            x,z,q = (panel[k][i] for k in ("probe_x","probe_z","query"))
            for k in sequence:
                if k == "v2":
                    start = perf_counter_ns()
                    decision = model.observe(x,z)
                    boundary = perf_counter_ns()
                    scores = model.transform(q)
                    end = perf_counter_ns()
                    mode = rt.MODES.index(decision.mode)
                elif k == "mae":
                    start = perf_counter_ns()
                    mode = latency._select(model,x,z,False)
                    boundary = perf_counter_ns()
                    if mode == 2:
                        scores = q.copy()
                    else:
                        estimator = model.full_ if mode == 0 else model.context_
                        scores = estimator.transform(q)
                    end = perf_counter_ns()
                else:
                    start = boundary = perf_counter_ns()
                    scores = model.full_.transform(q)
                    end = perf_counter_ns()
                if k != "full":
                    _require(mode == archived["mode/"+k][i],"Mode changed")
                _require(np.array_equal(scores.argmax(1),archived["pred/"+k][i]),"Decision changed")
                if sweep:
                    values[k].append([boundary-start,end-boundary])
                del scores
    return values


def summary(values):
    _require(set(values) == set(GROUPS),"Bad timing roster")
    result = {}
    for k in GROUPS:
        samples = np.asarray(values[k])
        _require(samples.shape == (PASSES*rt.W,2) and samples.dtype.kind in "iu" and
                 (samples[:,1] > 0).all() and
                 ((samples[:,0] == 0).all() if k=="full" else (samples[:,0] > 0).all()),
                 "Invalid paired durations")
        totals = samples.sum(axis=1)
        result[k] = dict(selection_ms=float(np.median(samples[:,0])/1e6),
                         total_ms=float(np.median(totals)/1e6),
                         p95_ms=float(np.percentile(totals,95)/1e6))
    return result


def _header():
    return dict(decisions=lock.checksum(ro.LOCK), clock="perf_counter_ns", repeat=0,
                warmup=1, passes=PASSES, windows=rt.W, probes=8, seed=SEED)


def run(records):
    ro.verify(records)
    conditions = {}
    with _single_cpu(None) as env:
        for i,tag in enumerate(table.PRIMARY):
            model, panel, data = _fit(tag,records)
            order = schedule(i)
            samples = _sweep(model,panel,data,order)
            conditions[tag] = dict(order=order,samples_ns=samples,ms=summary(samples))
            print(tag,conditions[tag]["ms"],flush=True)
    return dict(**_header(),environment=env,conditions=conditions)


def verify(path=FILE):
    r = lock.read(path)
    latency._environment(r.pop("environment"))
    conditions = r.pop("conditions")
    _equal(_header(),r,"Timing protocol")
    _require(tuple(conditions) == table.PRIMARY,"Timing panels")
    for i,tag in enumerate(table.PRIMARY):
        samples = conditions[tag]["samples_ns"]
        _equal(dict(order=schedule(i),samples_ns=samples,ms=summary(samples)),conditions[tag],tag)
    return dict(panels=len(conditions),timed_windows=len(conditions)*PASSES*rt.W*len(GROUPS))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path)
    cli.add_argument("--records",type=Path,default=rt.meter.RECORDS)
    args = cli.parse_args()
    if args.out:
        if args.out.exists():
            cli.error("Use a new report path")
        lock.write_json(args.out,run(args.records))
    print(verify(args.out or FILE))
