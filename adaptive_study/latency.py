"""Descriptive one-CPU timing of public predict calls on repeat zero.

Only the original profile estimator, the matched context control and the
adaptive estimator are refitted. No test labels, classification scoring,
GPU calls or competitor search. The timed interval includes public input
checks, feature construction and top-1 selection. I/O and sampling are excluded.
"""
import argparse
from contextlib import contextmanager
import gc
from hashlib import sha256
import json
from pathlib import Path
import platform
from time import perf_counter_ns

import numpy as np
import psutil
import sklearn
from threadpoolctl import threadpool_info, threadpool_limits

from gdm_estimators import PairedScoreRepair
from gdm_estimators.adaptive import AdaptiveScoreRepair
from physical_study.common import feature_digest
from . import audit, channels, fresh
from .channels import CAL, FIT


PREDICTIONS = Path(__file__).with_name("predictions")
TAGS = tuple(s+"_multiple" for s in channels.SOURCES) + ("fresh_food", "fresh_letters")
NAMES = ("profile", "context_boost", "adaptive")
BATCHES = (1, 32, 256)
WARMUP, REPEATS, SCHEDULE_SEED = 4, 41, 947033


@contextmanager
def _single_cpu(cpu):
    """Pin this process only. Restore its original CPU set on every exit path."""
    process = psutil.Process()
    allowed = process.cpu_affinity()
    if cpu is None:
        cpu = 12 if 12 in allowed else allowed[0]
    if cpu not in allowed:
        raise ValueError(f"CPU {cpu} unavailable in this process")
    try:
        process.cpu_affinity([cpu])
        with threadpool_limits(limits=1):
            pools = [{k: p[k] for k in ("internal_api", "version", "num_threads")}
                     for p in threadpool_info()]
            if process.cpu_affinity() != [cpu] or any(p["num_threads"] != 1 for p in pools):
                raise RuntimeError("Cannot establish one-CPU timing")
            yield dict(logical_cpu=cpu, threadpools=pools, gc_enabled=gc.isenabled(),
                       processor=platform.processor(), os=platform.system(),
                       python=platform.python_version(), numpy=np.__version__, sklearn=sklearn.__version__)
    finally:
        process.cpu_affinity(allowed)


def _inputs(tag, predictions, recordings):
    path = Path(predictions)/(tag+".json")
    audit.verify(path)
    report = json.loads(path.read_text(encoding="utf-8"))
    run = report["runs"][0]
    measured = tag.startswith("fresh_")
    source = tag.split("_")[1 if measured else 0]
    expected = ("fresh", "h2d", fresh.SEEDS[0]) if measured else ("sim", "multiple", channels.SEEDS[0])
    if (report["tag"] != tag or report["source"] != source or run["rep"] != 0
            or (report["kind"], report["condition"], run["seed"]) != expected):
        raise ValueError(f"{tag}: wrong experiment or repeat")
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as data:
        if measured:
            row = next(fresh.runs(source, recordings, labels=False))
            if (row["metadata"] != run["record"] or not np.array_equal(row["ids"], data["ids"][0])
                    or not np.array_equal(row["blocks"], data["blocks"][0])):
                raise ValueError(f"{tag}: different recording")
            z, x, query = row["z"], row["x"][:CAL], row["x"][CAL:]
        else:
            z = data["source/z"][0]
            x, panels, _ = channels.simulate(z, source, 0)
            query = panels["multiple"]
        reference = {name: data["test/"+name][0] for name in NAMES}
    for key, value in (("calibration", x), ("teacher", z[:CAL]),
                       ("received", query), ("test_source", z[CAL:])):
        if feature_digest(value) != run[key+"_sha256"]:
            raise ValueError(f"{tag}: {key} SHA-256 mismatch")
    info = dict(rep=0, seed=run["seed"], test_rows=len(query), classes=query.shape[1],
                decisions_sha256=report["decisions_sha256"], received_sha256=run["received_sha256"])
    return x, z[:CAL], query, reference, info


def _fit(x, z, seed, order):
    if len(x) != CAL or x.shape != z.shape:
        raise ValueError("Fit requires only the 1024 training and 256 validation pairs")
    models, times = {}, {}
    for name in order:
        if name == "profile":
            model, kwargs = PairedScoreRepair(), {}
        else:
            model = AdaptiveScoreRepair(random_state=seed, pursuit=name == "adaptive")
            kwargs = dict(validation=(x[FIT:], z[FIT:]))
        start = perf_counter_ns()
        model.fit(x[:FIT], z[:FIT], **kwargs)
        times[name] = perf_counter_ns()-start
        models[name] = model
    return models, times


def _differences(actual, expected):
    if actual.shape != expected.shape or actual.dtype.kind not in "iu":
        raise ValueError("Unexpected top-1 output")
    return np.flatnonzero(actual != expected)


def _benchmark(models, query, reference, rng):
    """Compare every public prediction against the frozen top-1 at the same row."""
    if len(query) < max(BATCHES) or set(models) != set(NAMES) or set(reference) != set(NAMES):
        raise ValueError("Incomplete benchmark")
    full = {k: _differences(models[k].predict(query), reference[k]).tolist() for k in NAMES}
    batches = {str(n): dict(order=[], methods={k: dict(samples_ns=[], mismatches=0,
                                                       warmup_mismatches=0) for k in NAMES})
               for n in BATCHES}
    rows_hash = sha256()
    for step in range(-WARMUP, REPEATS):
        for size in rng.permutation(BATCHES).tolist():
            indices = rng.choice(len(query), size=size, replace=False)
            rows_hash.update(np.asarray([size, *indices], dtype="<i8").tobytes())
            block = query[indices]
            batch = batches[str(size)]
            order = rng.permutation(NAMES).tolist()
            batch["order"].append(order)
            for name in order:
                model = models[name]
                start = perf_counter_ns()
                prediction = model.predict(block)
                elapsed = perf_counter_ns()-start
                stats = batch["methods"][name]
                errors = _differences(prediction, reference[name][indices])
                if step >= 0:
                    stats["samples_ns"].append(elapsed)
                    stats["mismatches"] += len(errors)
                else:
                    stats["warmup_mismatches"] += len(errors)
    match = not any(full.values())
    for batch in batches.values():
        for stats in batch["methods"].values():
            median, p95 = np.percentile(stats["samples_ns"], [50, 95], method="linear")
            stats.update(median_ms=float(median/1e6), p95_ms=float(p95/1e6))
            if stats["mismatches"] or stats["warmup_mismatches"]:
                match = False
    return dict(batches=batches, full_mismatch_indices=full, all_top1_match=match,
                sampled_rows_sha256=rows_hash.hexdigest())


def run(predictions=PREDICTIONS, recordings=fresh.RECORDS, cpu=None):
    """Refit and benchmark five conditions. Never drop calls with different decisions."""
    conditions = {}
    with _single_cpu(cpu) as environment:
        for i, tag in enumerate(TAGS):
            x, z, query, reference, info = _inputs(tag, predictions, recordings)
            rng = np.random.default_rng(SCHEDULE_SEED+i)
            order = rng.permutation(NAMES).tolist()
            models, times = _fit(x, z, info["seed"], order)
            info.update(schedule_seed=SCHEDULE_SEED+i, fit_order=order, fit_ns=times,
                        **_benchmark(models, query, reference, rng))
            conditions[tag] = info
            print(tag, "top-1 matches" if info["all_top1_match"] else "TOP-1 MISMATCH", flush=True)
    return dict(environment=environment, clock="perf_counter_ns", method="predict",
                warmup_calls=WARMUP, timed_calls=REPEATS, batch_sizes=list(BATCHES),
                conditions=conditions, all_top1_match=all(c["all_top1_match"] for c in conditions.values()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--predictions", type=Path, default=PREDICTIONS)
    cli.add_argument("--recordings", type=Path, default=fresh.RECORDS)
    cli.add_argument("--cpu", type=int)
    args = cli.parse_args()
    if args.out.exists():
        cli.error("Use a new report path")
    result = run(args.predictions, args.recordings, args.cpu)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    if not result["all_top1_match"]:
        cli.exit(1, "Archived and repeated predictions differ. Counts are saved in the report.\n")
