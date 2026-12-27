"""Audit the published latency report without fitting, timing or loading labels.

Check consistency with the frozen decisions, the recorded execution environment,
every randomized batch and the raw durations. Hardware state, elapsed time and
individual timed predictions cannot be independently recovered from this log.
"""
from hashlib import sha256
import json
from pathlib import Path
import struct

import numpy as np

from physical_study.audit import _equal, _object, _require
from . import audit


BASE = Path(__file__).resolve().parent
TAGS = ("food_multiple", "letters_multiple", "external_multiple", "fresh_food", "fresh_letters")
METHODS = ("profile", "context_boost", "adaptive")
SIZES = (1, 32, 256)
WARMUP, TIMED = 4, 41

# Compare with the recorded benchmark host, regardless of the verification host.
ENVIRONMENT = dict(
    logical_cpu=12, gc_enabled=True, processor="Intel64 Family 6 Model 183 Stepping 1, GenuineIntel",
    os="Windows", python="3.13.1", numpy="2.3.2", sklearn="1.8.0",
    threadpools=[dict(internal_api=api, version=version, num_threads=1)
                 for api, version in (("openblas", "0.3.30"), ("openmp", None), ("openblas", "0.3.28"))],
)


def _reference(tag, folder, frozen):
    """Use only the five relevant entries of the pre-scoring prediction lock."""
    path = folder / (tag+".json")
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    _equal(frozen["json"], sha256(raw).hexdigest(), tag+" prediction report SHA-256")
    report = json.loads(raw, object_pairs_hook=_object)
    _equal(frozen["npz"], report["decisions_sha256"], tag+" prediction NPZ binding")
    checked = audit.verify(path)  # includes the actual NPZ digest, decision roster and indices
    measured = tag.startswith("fresh_")
    source = tag.removeprefix("fresh_").removesuffix("_multiple")
    seed, n = (936101, 768) if measured else (913361, 1024)
    _require(checked["replicates"] == 5 and checked["rows"] == 5*n, tag+" decision shape")
    _require(report["source"] == source and report["tag"] == tag
             and report["kind"] == ("fresh" if measured else "sim")
             and report["condition"] == ("h2d" if measured else "multiple"), tag+" condition")
    run = report["runs"][0]
    _equal(0, run["rep"], tag+" prediction repeat")
    _equal(seed, run["seed"], tag+" prediction seed")
    _require(run["methods"]["context_boost"]["config"]["pursuit"] is False,
             tag+" matched control")
    return dict(rep=0, seed=seed, test_rows=n, classes=audit.CLASSES[source],
                decisions_sha256=frozen["npz"], received_sha256=run["received_sha256"])


def _schedule(seed, n):
    """Regenerate permutations by index and independently encode row IDs."""
    rng = np.random.default_rng(seed)
    def shuffled(items):
        return [items[j] for j in rng.permutation(len(items))]
    fit = shuffled(METHODS)
    orders = {str(size): [] for size in SIZES}
    digest = sha256()
    for _ in range(WARMUP+TIMED):
        for size in shuffled(SIZES):
            rows = rng.choice(n, size, replace=False)
            digest.update(struct.pack(f"<{size+1}q", size, *rows))
            orders[str(size)].append(shuffled(METHODS))
    return fit, orders, digest.hexdigest()


def _statistics(row, where):
    times = row["samples_ns"]
    _require(type(times) is list and len(times) == TIMED
             and all(type(v) is int and v > 0 for v in times), where+" durations")
    # Linear interpolation with 41 points has integer ranks 20 and 38, zero-based.
    ordered = sorted(times)
    expected = dict(samples_ns=times, mismatches=0, warmup_mismatches=0,
                    median_ms=ordered[20]/1_000_000, p95_ms=ordered[38]/1_000_000)
    _equal(expected, row, where)


def _condition(tag, row, reference, seed):
    fit, orders, digest = _schedule(seed, reference["test_rows"])
    _require(list(row["fit_ns"]) == fit and all(type(ns) is int and ns > 0
             for ns in row["fit_ns"].values()), tag+" fit order or durations")
    expected = dict(reference, schedule_seed=seed, fit_order=fit, fit_ns=row["fit_ns"],
                    sampled_rows_sha256=digest, all_top1_match=True,
                    full_mismatch_indices={name: [] for name in METHODS})
    _equal(expected, {k: v for k, v in row.items() if k != "batches"}, tag)
    _require(row["batches"].keys() == orders.keys(), tag+" batch roster")
    for size, sequence in orders.items():
        batch = row["batches"][size]
        where = f"{tag} batch {size}"
        _require(set(batch) == {"methods", "order"} and set(batch["methods"]) == set(METHODS),
                 where+" methods")
        _equal(sequence, batch["order"], where+" order")
        for name in METHODS:
            _statistics(batch["methods"][name], where+" "+name)


def verify(path=BASE/"latency.json", predictions=BASE/"predictions", lock=BASE/"decisions.json"):
    """Check all five conditions against the frozen archives, returning scalar counts."""
    try:
        raw = Path(path).read_bytes().replace(b"\r\n", b"\n")
        report = json.loads(raw, object_pairs_hook=_object)
        frozen = json.loads(Path(lock).read_bytes(), object_pairs_hook=_object)["files"]
        panels = report.pop("conditions")
        expected = dict(environment=ENVIRONMENT, clock="perf_counter_ns", method="predict",
                        warmup_calls=WARMUP, timed_calls=TIMED, batch_sizes=list(SIZES),
                        all_top1_match=True)
        _equal(expected, report, "Latency report")
        _require(tuple(panels) == TAGS, "Wrong condition roster or order")
        for i, tag in enumerate(TAGS):
            ref = _reference(tag, Path(predictions), frozen[tag])
            _condition(tag, panels[tag], ref, 947033+i)
    except (OSError, KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
        raise ValueError(f"Invalid latency evidence: {exc}") from exc
    groups = len(TAGS)*len(METHODS)*len(SIZES)
    return dict(conditions=len(TAGS), methods=len(METHODS), logical_cpu=ENVIRONMENT["logical_cpu"],
                full_calls=len(TAGS)*len(METHODS), timed_calls=groups*TIMED,
                warmup_calls=groups*WARMUP, all_top1_match=True, report_sha256=sha256(raw).hexdigest())


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2, allow_nan=False))
