"""Descriptive CPU costs after prediction lock. No class labels or device access.

Every measured pass follows the original 16 windows. observe and transform
are adjacent and share one clock boundary. full and context time the fixed
payload transformations. teacher and mae each run both models on probes
from scratch. Only --out refits models. --verify checks recorded evidence
without needing the original duration recordings or performing measurements.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from adaptive_study.latency import _single_cpu
from gdm_estimators.switching import MODES, ScoreChannelSwitch
from physical_study.audit import _equal, _require
from . import experiment as ex, lock, meter


TAGS = ("food_main", "letters_main", "external_main", "food_meter", "letters_meter")
GROUPS = ("switch", "full", "context", "teacher", "mae")
OPERATIONS = ("observe", "transform", "observe_transform", *GROUPS[1:])
WINDOWS, WARMUP, PASSES, SEED = 16, 1, 3, 818351


def _schedule(seed):
    rng = np.random.default_rng(seed)
    return [[rng.permutation(GROUPS).tolist() for _ in range(WINDOWS)]
            for _ in range(WARMUP+PASSES)]


def _archive(tag, frozen):
    source, panel = tag.split("_")
    stem = ex.DEST / tag
    files = dict(json=lock.checksum(stem.with_suffix(".json")), npz=ex.digest(stem.with_suffix(".npz")))
    _equal(frozen["files"][tag], files, tag+" decision lock")
    archive, runs = ex.read(ex.DEST, tag)
    _require(len(runs) == 5 and archive.keys() == lock._expected_keys(), tag+" decision roster")
    info = runs[0]
    lock._check_fit(info, source, tag, 0)
    data = {k: v[0] for k, v in archive.items()}
    ex.audit.check(data, info)
    width = 32 if panel == "meter" else 64
    _require(data["ids"].shape == (WINDOWS, width), tag+" payload size")
    record = dict(rep=0, seed=info["seed"], payload_rows=width, classes=info["d"],
                  decisions=files, inputs=info["inputs"], side_sha256=info["side_sha256"],
                  modes={name: data["mode/"+name].tolist() for name in ex.POLICIES})
    return record, data, info


def _fit(tag, records, data, info):
    source, name = tag.split("_")
    if name == "meter":
        row = next(meter.runs(source, records))
        _equal(info["record"], row["metadata"], "Measurement log")
    else:
        original = ex.source_data(source)
        row = {k: original[k][0] for k in ("z", "ids")}
    _require(np.array_equal(row["ids"], data["ids"].ravel()), "Query ID order")
    x, panels = ex.inputs(source, 0, row)
    z, panel = row["z"], panels[name]
    lock._raw_check(data, info, x, z, panel)
    _require(x.shape == z[:ex.CAL].shape, "Only calibration scores may enter training")
    switch = ScoreChannelSwitch(random_state=info["seed"])
    switch.fit(x[:ex.FIT], z[:ex.FIT], validation=(x[ex.FIT:], z[ex.FIT:ex.CAL]))
    _equal(info["side_sha256"], ex.feature_digest(switch.full_.context_.bank), "Response bank")
    _equal(info["reference"], {str(k): v.tolist() for k, v in switch.reference_.items()}, "Detector")
    return switch, panel


def _select(model, x, z, teacher):
    """One independent probe-only call, including both transformations and tie handling."""
    estimates = np.stack((model.full_.transform(x), model.context_.transform(x), x))
    mae = abs(estimates-z).mean(axis=(1, 2))
    if teacher:
        hits = (estimates.argmax(2) == z.argmax(1)).sum(1)
        return int(np.lexsort((mae, -hits))[0])
    return int(mae.argmin())


def _parity(model, panel, archived):
    """Check all seven policies in repeat zero, outside timed regions."""
    chosen, _ = ex.choose(model, panel["probe_x"], panel["probe_z"])
    for key, actual in chosen.items():
        _require(np.array_equal(actual, archived[key]), "Different "+key)
    model.reset()
    for i, query in enumerate(panel["query"]):
        decision = model.observe(panel["probe_x"][i], panel["probe_z"][i])
        _require(MODES.index(decision.mode) == archived["mode/switch"][i], "Different observe")
        fixed = [model.full_.predict(query), model.context_.predict(query), query.argmax(1)]
        for name, actual in zip(MODES, fixed, strict=True):
            _require(np.array_equal(actual, archived["pred/"+name][i]), "Different "+name)
        _require(np.array_equal(model.predict(query), archived["pred/switch"][i]), "Different predict")
        for name in ex.POLICIES:
            selected = fixed[chosen["mode/"+name][i]]
            _require(np.array_equal(selected, archived["pred/"+name][i]), "Different policy "+name)


def _benchmark(model, panel, archived, order):
    """All windows occur equally often, including ones where no repair is used."""
    samples = {k: [] for k in OPERATIONS}
    for sweep, groups in enumerate(order):
        model.reset()
        for i, sequence in enumerate(groups):
            x, z, q = (panel[k][i] for k in ("probe_x", "probe_z", "query"))
            elapsed = {}
            for name in sequence:
                if name == "switch":
                    start = perf_counter_ns()
                    decision = model.observe(x, z)
                    boundary = perf_counter_ns()
                    scores = model.transform(q)
                    end = perf_counter_ns()
                    elapsed.update(observe=boundary-start, transform=end-boundary,
                                   observe_transform=end-start)
                    _require(MODES.index(decision.mode) == archived["mode/switch"][i],
                             "Changed timed switch mode")
                elif name in ("teacher", "mae"):
                    teacher = name == "teacher"
                    start = perf_counter_ns()
                    mode = _select(model, x, z, teacher)
                    elapsed[name] = perf_counter_ns()-start
                    _require(mode == archived["mode/"+name][i], "Changed timed "+name)
                    continue
                else:
                    estimator = model.full_ if name == "full" else model.context_
                    start = perf_counter_ns()
                    scores = estimator.transform(q)
                    elapsed[name] = perf_counter_ns()-start
                _require(np.array_equal(scores.argmax(1), archived["pred/"+name][i]),
                         "Changed timed predictions for "+name)
                del scores
            if sweep >= WARMUP:
                for key in OPERATIONS:
                    samples[key].append(elapsed[key])
    costs = {}
    for key, times in samples.items():
        median, p95 = np.percentile(times, [50, 95], method="linear")
        costs[key] = dict(samples_ns=times, median_ms=float(median/1e6), p95_ms=float(p95/1e6))
    return costs


def _design():
    return dict(clock="perf_counter_ns", windows=WINDOWS, probes=8, warmup_passes=WARMUP,
                measured_passes=PASSES, decision_lock_sha256=lock.checksum(lock.LOCK))


def run(records=meter.RECORDS, cpu=None):
    frozen = lock.read(lock.LOCK)
    conditions = {}
    with _single_cpu(cpu) as environment:
        for i, tag in enumerate(TAGS):
            binding, data, info = _archive(tag, frozen)
            model, panel = _fit(tag, records, data, info)
            _parity(model, panel, data)
            order = _schedule(SEED+i)
            costs = _benchmark(model, panel, data, order)
            conditions[tag] = dict(binding, all_modes_match=True, all_top1_match=True,
                                   order=order, schedule_seed=SEED+i, operations=costs)
            print("Verified and measured", tag, flush=True)
    return dict(_design(), environment=environment, conditions=conditions)


def _statistics(costs):
    """Reconstruct linear percentiles using integer ranks and check paired intervals."""
    _require(set(costs) == set(OPERATIONS), "Wrong operation roster")
    for name in OPERATIONS:
        entry = costs[name]
        values = entry["samples_ns"]
        _require(type(values) is list and len(values) == WINDOWS*PASSES
                 and all(type(v) is int and v > 0 for v in values), name+" samples")
        ordered = sorted(values)
        def percentile(p):
            lo, remainder = divmod(p*(len(values)-1), 100)
            return ((100-remainder)*ordered[lo]+remainder*ordered[lo+1])/100_000_000
        _equal(dict(samples_ns=values, median_ms=percentile(50), p95_ms=percentile(95)),
               entry, name)
    for a, b, total in zip(*(costs[k]["samples_ns"] for k in OPERATIONS[:3]), strict=True):
        _require(a+b == total, "Inconsistent observe and transform pair")


def _environment(env):
    _require(type(env["logical_cpu"]) is int and env["logical_cpu"] >= 0 and
             type(env["gc_enabled"]) is bool, "Invalid process metadata")
    for k in ("processor", "os", "python", "numpy", "sklearn"):
        _require(type(env[k]) is str and (k == "processor" or env[k]), "Missing "+k)
    _require(type(env["threadpools"]) is list and env["threadpools"], "Thread pool metadata")
    for pool in env["threadpools"]:
        _equal(1, pool["num_threads"], "Numerical threads")
        _require(type(pool["internal_api"]) is str and pool["internal_api"], "Thread pool library")


def verify(path):
    """Offline consistency check. Durations and timed outputs cannot be re-observed from JSON."""
    try:
        frozen = lock.read(lock.LOCK)
        report = lock.read(Path(path))
        conditions = report.pop("conditions")
        _environment(report.pop("environment"))
        _equal(_design(), report, "Timing protocol")
        _require(tuple(conditions) == TAGS, "Timing panel order")
        for i, tag in enumerate(TAGS):
            binding, _, _ = _archive(tag, frozen)
            row = conditions[tag]
            _statistics(row.pop("operations"))
            expected = dict(binding, all_modes_match=True, all_top1_match=True,
                            order=_schedule(SEED+i), schedule_seed=SEED+i)
            _equal(expected, row, tag)
    except (OSError, KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
        raise ValueError(f"Bad timing evidence: {exc}") from exc
    return dict(conditions=len(TAGS), operations=len(OPERATIONS), samples_per_operation=WINDOWS*PASSES,
                samples=len(TAGS)*len(OPERATIONS)*WINDOWS*PASSES, all_modes_match=True, all_top1_match=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path)
    action.add_argument("--verify", type=Path)
    cli.add_argument("--records", type=Path, default=meter.RECORDS)
    cli.add_argument("--cpu", type=int)
    args = cli.parse_args()
    if args.out:
        if args.out.exists():
            cli.error("Use a new report path")
        result = run(args.records, args.cpu)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        lock.write_json(args.out, result)
    print(json.dumps(verify(args.out or args.verify), indent=2, allow_nan=False))
