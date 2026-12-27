"""Verify physical-study decision archives without acquisition or model fitting.

The archive establishes decisions, agreement with stored labels, and selection
among the retained validation finalists using the reported parameter budgets.
The test labels for known sources are compared with the published image IDs.
This calculation does not authenticate the sensor traces or fitted arrays.
Extra acquisition metadata and diagnostics are left intact.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .stats import summarize


REFERENCE = Path(__file__).resolve().parents[1] / "paired_study" / "results"
CLASSES = {"food": 101, "letters": 47}


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _object(items):
    obj = dict(items)
    _require(len(obj) == len(items), "Duplicate JSON key")
    return obj


def _equal(expected, stored, where):
    """Keep integral counts, booleans and floating estimates distinct."""
    if isinstance(expected, dict):
        _require(type(stored) is dict and expected.keys() == stored.keys(), where + " keys")
        for key, value in expected.items():
            _equal(value, stored[key], where + "." + key)
    elif isinstance(expected, list):
        _require(type(stored) is list and len(expected) == len(stored), where + " length")
        for i, value in enumerate(expected):
            _equal(value, stored[i], f"{where}[{i}]")
    elif type(expected) is float:
        _require(type(stored) in (float, int)
                 and math.isclose(stored, expected, abs_tol=1e-12, rel_tol=1e-12), where)
    else:
        _require(type(stored) is type(expected) and stored == expected, where)


def _classes(data, prefix, shape, d):
    result = {}
    for key in data.files:
        if key.startswith(prefix):
            name, a = key[len(prefix):], data[key]
            _require(name and "/" not in name and a.shape == shape and a.dtype.kind in "iu"
                     and a.min() >= 0 and int(a.max()) < d, f"Invalid class indices in {key}")
            result[name] = a
    return result


def _verify_validation(runs, val, test):
    _require("teacher" in val and {"identity", "profile"} <= val.keys(), "Missing validation rows")
    roster = set(val) - {"teacher"}
    expected = (roster - {"identity"}) | {"raw", "selected", "clean", "quant", "clean_profile"}
    _require(expected == test.keys(), "Test decision roster differs from validation roster")
    selected = []
    for i, run in enumerate(runs):
        _require(type(run) is dict, f"Invalid run {i}")
        table = run.get("methods")
        _require(type(table) is dict and table.keys() == roster, f"Run {i} method roster")
        eligible = {}
        for name, row in table.items():
            _require(type(row) is dict, f"Invalid metadata for {name}")
            hits = int(np.count_nonzero(val[name][i] == val["teacher"][i]))
            _equal(hits, row.get("hits"), f"Run {i} validation hits for {name}")
            size = row.get("bytes")
            _require(type(size) is int and size >= 0, f"Run {i} parameter bytes for {name}")
            if name == "identity":
                _require(size == 0, "Identity must have zero parameter bytes")
            if name == "student" and row.get("config") == {"unavailable": True}:
                _require(run.get("profiles") == 0 and size == 8
                         and np.array_equal(test["student"][i], test["raw"][i])
                         and np.array_equal(val["student"][i], val["identity"][i]),
                         f"Run {i} incorrect empty-bank fallback")
            if name != "profile" and size <= 1_048_576:
                eligible[name] = (hits, -size)
        # max returns the first maximizer in JSON insertion order on an exact tie.
        winner = max(eligible, key=eligible.get)
        _require(run.get("selected") == winner, f"Run {i} validation selection")
        method = "raw" if winner == "identity" else winner
        _require(np.array_equal(test[method][i], test["selected"][i]), f"Run {i} selected decisions")
        selected.append(winner)
    return selected


def _check_labels(source, ids, labels):
    """Use only the original test ID order and labels, never target predictions."""
    manifest = json.loads((REFERENCE / "release.json").read_text(encoding="utf-8"),
                          object_pairs_hook=_object)
    with (REFERENCE / (source + ".npz")).open("rb") as file:
        expected = manifest["sha256"][f"paired_study/results/{source}.npz"]
        _require(hashlib.file_digest(file, "sha256").hexdigest() == expected,
                 "Reference label archive SHA-256 mismatch")
        file.seek(0)
        with np.load(file, allow_pickle=False) as data:
            original = data["labels"]
    _require(original.ndim == 1 and int(ids.max()) < len(original), "Test ID out of range")
    _require(np.array_equal(original[ids], labels), "Label does not match the published image ID")


def _primary(labels, test, blocks, stored):
    """Reconstruct paired net counts and bootstrap frequencies directly from IDs."""
    a = test["profile"] == labels
    b = test["selected"] == labels
    net = int(a.sum()) - int(b.sum())
    _equal(net * 100. / labels.size, stored["delta_pp"], "Independent primary delta")
    for width, field in ((1, "ci95_pp"), (2, "paired2_ci95_pp")):
        rng = np.random.default_rng(622111 + width - 1)
        totals = np.zeros(10_000, dtype=np.int64)
        for row, hit_a, hit_b in zip(blocks, a, b, strict=True):
            # Distinct temporal units in acquisition order. No reshape of pooled rows.
            _, idx = np.unique(row, return_index=True)
            starts = np.sort(idx)[::width]
            gains = np.add.reduceat(hit_a.astype(np.int64), starts)
            gains -= np.add.reduceat(hit_b.astype(np.int64), starts)
            k = len(starts)
            chunk = max(1, 200_000 // k)
            for start in range(0, len(totals), chunk):
                part = totals[start:start + chunk]
                part += rng.choice(gains, size=(len(part), k), replace=True).sum(axis=1)
        totals.sort()
        # Linear percentiles on 10,000 sorted draws, using exact rational ranks.
        interval = []
        for p in (25, 975):
            i, rem = divmod(p * 9999, 1000)
            count = ((1000 - rem) * int(totals[i]) + rem * int(totals[i + 1])) / 1000
            interval.append(100. * count / labels.size)
        _equal(interval, stored[field], "Independent primary " + field)


def _audit(report, data):
    _require(len(data.files) == len(set(data.files)), "Duplicate NPZ member")
    _require({"ids", "labels", "blocks"} <= set(data.files), "Missing frame metadata")
    ids, labels, blocks = data["ids"], data["labels"], data["blocks"]
    _require(labels.dtype == np.uint8 and labels.ndim == 2 and labels.size, "Invalid test labels")
    _require(ids.shape == labels.shape and ids.dtype.kind in "iu" and ids.min() >= 0
             and np.unique(ids).size == ids.size, "Invalid or repeated frame IDs")
    _require(blocks.shape == labels.shape, "Block shape differs from label shape")
    runs = report.get("runs")
    r, n = labels.shape
    _require(type(runs) is list and len(runs) == r, "Wrong number of runs")
    # Unknown sources can be used for small fixtures. Never infer class count
    # from a subset of observed labels, which may omit classes.
    source = report.get("source", "fixture")
    _require(type(source) is str, "Invalid source name")
    d = CLASSES.get(source, 256)
    _require(int(labels.max()) < d, "Out-of-range test label")
    if source in CLASSES:
        _check_labels(source, ids, labels)
    test = _classes(data, "test/", (r, n), d)
    val = _classes(data, "val/", (r, 256), d)
    selected = _verify_validation(runs, val, test)
    replay = summarize({k: p.ravel() for k, p in test.items()},
                       labels.ravel(), blocks.ravel(), np.repeat(np.arange(r), n))
    for name in ("accuracy", "contrasts", "design"):
        _equal(replay[name], report.get(name), name)
    primary = report["contrasts"]["selected"]
    _primary(labels, test, blocks, primary)
    return dict(rows=labels.size, replicates=r, selected=selected, delta_pp=primary["delta_pp"],
                ci95_pp=primary["ci95_pp"], paired2_ci95_pp=primary["paired2_ci95_pp"])


def verify(path):
    """Read one JSON and its same-stem NPZ. Raise ValueError on inconsistent results."""
    path = Path(path)
    _require(path.suffix == ".json", "Expected a JSON report")
    report = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_object)
    _require(type(report) is dict, "Expected a JSON object")
    with path.with_suffix(".npz").open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
        _require(digest == report.get("decisions_sha256"), "Decision archive SHA-256 mismatch")
        file.seek(0)
        with np.load(file, allow_pickle=False) as data:
            return dict(source=path.stem, **_audit(report, data))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("reports", nargs="+", type=Path)
    result = [verify(path) for path in cli.parse_args().reports]
    print(json.dumps({"verified": result}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
