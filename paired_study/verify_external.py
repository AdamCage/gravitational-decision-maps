"""Audit one exported paired study or a complete food/letters pair with NumPy alone.

The export verifies selection between recorded finalists, predictions, metrics and
timing arithmetic. It does not certify training, unseen grid points, the physical
timing environment or the provenance of labels and features absent from the archive.
"""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re

import numpy as np


LIMIT = 1 << 20
SEEDS = (398111, 398137, 398171, 398191, 398213)
STRESS = ("clean", "coarse", "double", "redrawn", "white")
TIMING = ("1", "32", "512")
SOURCES = {"food": (101, 75750, 25250), "letters": (47, 112800, 18800)}
ORDER = ("identity", "offset", "direct", "residual", "distill", "mlp", "krr", "nystrom",
         "attention", "profile", "one_axis", "mahalanobis", "clip", "student", "mix")
MIX = ("identity", "residual", "nystrom", "one_axis", "mahalanobis", "student", "mlp")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def number(x):
    return type(x) in (float, int) and math.isfinite(x)


def equal(actual, expected, context):
    require(number(actual) and math.isclose(actual, expected, abs_tol=1e-12, rel_tol=1e-12),
            f"{context}: found {actual}, expected {expected}")


def parameter_bytes(name, cfg, sizes, d, r):
    """Derive dense payload sizes independently of fitted model objects."""
    def option(key, values):
        x = cfg[key]
        require(number(x) and x in values, f"{name}: illegal {key}")
        return x

    if name in ("direct", "residual", "distill"):
        option("penalty", (10., 1., .1, .01, .001, .0001))
        return 8 * d * (d + 1)
    if name == "mlp":
        option("penalty", (.01, 1.))
        require(type(cfg["iterations"]) is int and 1 <= cfg["iterations"] <= 150
                and type(cfg["converged"]) is bool, "Invalid MLP diagnostics")
        return 8 * ((d + 1) * 96 + 97 * d)
    if name in ("krr", "nystrom"):
        option("gamma", (.05, .25, 1., 3.))
        option("decay", (.001, .03, 1.))
        require(type(cfg["residual"]) is bool, f"{name}: invalid residual flag")
        count = option("count", (128, 512)) if name == "nystrom" else 1024
        return 8 * (2 * count * d + 1)
    if name == "attention":
        option("gamma", (1., 5., 15.))
        return 8 * (2 * 1024 * d + 1)
    if name == "profile":
        option("cutoff", (.025,))
        return 8 * (r * (d + 1) + 1)
    if name == "mahalanobis":
        shrink = option("shrink", (1., .5, .1, .01, .001, 1e-6))
        # At unit shrinkage the axis and bank share one array.
        return 8 * ((1 if shrink == 1 else 2) * r * d + 2 * r + 1)
    if name == "clip":
        option("radius", range(2, 8))
        return 8
    if name == "student":
        option("scale", (.3, .6, 1., 2.))
        return 8 * (r * d + 1)
    if name == "mix":
        a, b = cfg["left"], cfg["right"]
        option("weight", (.25, .5, .75))
        require(a in sizes and b in sizes and a in MIX and b in MIX and MIX.index(a) < MIX.index(b),
                "Unregistered mixture")
        result = sizes[a] + sizes[b] + 8
        require(result <= LIMIT, "Over-budget mixture")
        return result
    require(cfg == {}, f"Unexpected configuration for {name}")
    return {"identity": 0, "offset": 8 * d, "one_axis": 8 * (d * (d + 1) + 1)}[name]


def verify_timing(run, best, sizes, r):
    fit = run["fit_seconds"]
    require(set(fit) == {"linear", "mlp", "kernels", "profile", "domain", "mix"}
            and all(number(t) and t >= 0 for t in fit.values()), "Invalid fitting times")
    timing = run["timing"]
    compiled = timing["compiled_parameter_bytes"]
    dense = {k: sizes[k] for k in ("profile", best)}
    # Sparse paths store two indices, two coefficients and a squared length per ray.
    components = {**sizes, "profile": 40 * r + 16, "one_axis": 16, "student": 40 * r + 16}
    if best == "mix":
        cfg = run["methods"]["mix"]["config"]
        components["mix"] = components[cfg["left"]] + components[cfg["right"]] + 8
    sparse = {k: components[k] for k in dense}
    require(all(type(v) is int and 0 <= v <= LIMIT for v in compiled.values())
            and (compiled == dense or (r > 0 and compiled == sparse)), "Invalid timing payload")
    require(set(timing["batches"]) == set(TIMING), "Missing timing batch")
    ratios = {}
    for batch, item in timing["batches"].items():
        require(set(item["samples_ns"]) == set(item["p95_ns"]) == set(dense),
                f"Batch {batch}: wrong timing competitors")
        tail = {}
        for name, samples in item["samples_ns"].items():
            require(len(samples) == 101 and all(type(t) is int and t > 0 for t in samples),
                    f"Batch {batch}: invalid nanosecond samples for {name}")
            # With 101 samples the linear 0.95 quantile is exactly order statistic 96.
            tail[name] = sorted(samples)[95]
            equal(item["p95_ns"][name], tail[name], f"Batch {batch}: {name} p95")
        ratios[batch] = tail["profile"] / tail[best]
        equal(item["ratio"], ratios[batch], f"Batch {batch}: latency ratio")
    return ratios


def verify_run(run, i, methods, data, d):
    require(run["seed"] == SEEDS[i], f"Run {i}: incorrect seed")
    rows = run["methods"]
    require(set(rows) == set(methods), f"Run {i}: missing or extra method")
    r = rows["profile"]["config"]["profiles"]
    require(type(r) is int and 0 <= r <= d and ("student" in rows) == (r > 0),
            f"Run {i}: profile count")
    sizes, matches = {}, {}
    teacher = data["validation/teacher"][i]
    for name in methods:
        row = rows[name]
        sizes[name] = parameter_bytes(name, row["config"], sizes, d, r)
        require(type(row["bytes"]) is int and sizes[name] == row["bytes"],
                f"Run {i}: wrong parameter bytes for {name}")
        matches[name] = int(np.count_nonzero(data["validation/" + name][i] == teacher))
        require(type(row["hits"]) is int and row["hits"] == matches[name],
                f"Run {i}: validation hits for {name}")
    # The registration order is fixed here, independent of JSON object ordering.
    eligible = [name for name in methods if name != "profile" and sizes[name] <= LIMIT]
    best = max(eligible, key=lambda k: (matches[k], -sizes[k]))
    require(run["selected"] == best, f"Run {i}: expected competitor {best}")
    require(np.array_equal(data["selected"][i], data[best][i]), f"Run {i}: selected predictions")
    if best == "identity":
        for kind in STRESS:
            require(np.array_equal(data[kind + "/selected"][i], data[kind + "/identity"][i]),
                    f"Run {i}: {kind} identity mismatch")
    return verify_timing(run, best, sizes, r)


def interval(count, labels):
    """Reconstruct the multinomial bootstrap from per-image paired changes."""
    rng = np.random.default_rng(711111)
    m = len(SEEDS)
    delta = np.zeros(10000, dtype=np.int64)
    for label in np.unique(labels):
        group = count[labels == label]
        # All five predictions of a single image are resampled as a unit.
        freq = np.histogram(group, bins=np.arange(-m, m + 2))[0]
        draws = rng.multinomial(len(group), freq / len(group), size=len(delta))
        for j in np.flatnonzero(freq):
            delta += (int(j) - m) * draws[:, j]
    return np.quantile(100 * delta / (m * len(labels)), [.025, .975])


def verify_summary(summary, labels, pred, methods, ratios, runs):
    correct = {k: v == labels for k, v in pred.items() if not k.startswith("validation/")}
    require(set(summary["accuracy"]) == set(correct), "Incomplete accuracy table")
    for name, a in correct.items():
        equal(summary["accuracy"][name], np.count_nonzero(a) / a.size, name + " accuracy")
    contrasts = set(methods) - {"profile"} | {"selected"}
    require(set(summary["contrasts"]) == contrasts, "Incomplete contrast table")
    confidence = {}
    for k in sorted(contrasts):
        row = summary["contrasts"][k]
        change = correct["profile"].astype(np.int8) - correct[k]
        wins, losses = int((change > 0).sum()), int((change < 0).sum())
        require(type(row["wins"]) is int and type(row["losses"]) is int
                and (row["wins"], row["losses"]) == (wins, losses), k + " wins or losses")
        equal(row["delta_pp"], 100 * (wins - losses) / change.size, k + " paired change")
        require(len(row["by_seed_pp"]) == len(SEEDS), k + " per-seed length")
        for i, total in enumerate(change.sum(axis=1)):
            equal(row["by_seed_pp"][i], 100 * int(total) / len(labels), k + " by seed")
        count = change.sum(axis=0, dtype=np.int8)
        key = count.tobytes()
        if key not in confidence:
            confidence[key] = interval(count, labels)
        bounds = confidence[key]
        require(len(row["ci95_pp"]) == 2, k + " confidence interval shape")
        for actual, expected in zip(row["ci95_pp"], bounds):
            equal(actual, expected, k + " paired interval")
        if k == "selected":
            accuracy_pass = 100 * (wins - losses) >= change.size and bounds[0] > 0
    clean = correct["clean/identity"]
    dropped = int(clean.sum()) - int(correct["clean/profile"].sum())
    equal(summary["clean_loss_pp"], 100 * dropped / clean.size, "Clean degradation")
    require(set(summary["median_p95_ratio"]) == set(TIMING), "Incomplete median latency ratios")
    medians = {n: sorted(r[n] for r in ratios)[len(SEEDS) // 2] for n in TIMING}
    for n in medians:
        equal(summary["median_p95_ratio"][n], medians[n], n + " median latency ratio")
    gate = {
        "accuracy": bool(accuracy_pass),
        "clean": 1000 * dropped <= 3 * clean.size,
        "latency": max(medians.values()) <= 1.25,
        "memory": all(run["methods"]["profile"]["bytes"] <= LIMIT and
                      run["timing"]["compiled_parameter_bytes"]["profile"] <= LIMIT for run in runs),
    }
    require(set(summary["gate"]) == set(gate) and all(summary["gate"][k] is v for k, v in gate.items()),
            f"Incorrect gates, expected {gate}")
    require(summary["passed"] is all(gate.values()), "Wrong source-level decision")
    return gate


def audit(report, data):
    source = report["source"]
    require(source in (*SOURCES, "fixture"), "Unregistered source")
    d, n, train = (report[k] for k in ("classes", "queries", "training_rows"))
    require(all(type(v) is int for v in (d, n, train)) and 3 <= d <= 255 and n >= 512 and train > 6400,
            "Invalid source dimensions")
    if source in SOURCES:
        classes, max_train, max_test = SOURCES[source]
        require(d == classes and train <= max_train and n <= max_test, "Wrong source dimensions")
    require(number(report["head_seconds"]) and report["head_seconds"] >= 0
            and type(report["cpu"]) is int and report["cpu"] >= 0, "Invalid runtime metadata")
    require(re.fullmatch("[0-9a-f]{64}", report["input_sha256"]) is not None, "Invalid input digest")
    for k in ("python", "numpy", "numba", "scipy", "sklearn", "host"):
        require(isinstance(report["versions"][k], str) and report["versions"][k], f"Missing {k}")
    runs = report["runs"]
    require(len(runs) == len(SEEDS), "Expected all five repetitions")
    blocks, labels, hashes = (data[k] for k in ("blocks", "labels", "test_hashes"))
    require(blocks.shape == (5, 1280) and blocks.dtype.kind in "iu", "Invalid calibration blocks")
    expected_order = np.random.default_rng(220399).permutation(train)
    require(np.array_equal(blocks.ravel(), expected_order[:6400]), "Wrong calibration allocation")
    require(labels.shape == (n,) and labels.dtype == np.uint8 and labels.max() < d, "Invalid labels")
    require(hashes.shape == (n,) and np.unique(hashes).size == n, "Missing or duplicate test hashes")
    if source in SOURCES:
        require(hashes.dtype.kind == "U" and all(re.fullmatch("[0-9a-f]{64}", h) for h in hashes),
                "Invalid SHA-256 test hashes")
        require(np.bincount(labels).max() <= max_test // d, "Too many rows in one class")
    methods = [k for k in ORDER if k != "student" or k in runs[0]["methods"]]
    tests = set(methods) | {"selected"} | {
        f"{z}/{k}" for z in STRESS for k in ("profile", "identity", "selected")}
    valid = {"validation/" + k for k in [*methods, "teacher"]}
    require(set(data) == tests | valid | {"blocks", "labels", "test_hashes"}, "Unexpected prediction set")
    pred = {k: data[k] for k in tests | valid}
    for k, p in pred.items():
        require(p.shape == (len(SEEDS), 256 if k in valid else n)
                and p.dtype == np.uint8 and p.max() < d, f"Invalid predictions for {k}")
    clean = pred["clean/identity"]
    require(np.all(clean == clean[0]), "Clean identity depends on calibration seed")
    ratios = [verify_run(run, i, methods, pred, d) for i, run in enumerate(runs)]
    return verify_summary(report["summary"], labels, pred, methods, ratios, runs)


def read_object(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "Duplicate JSON key")
    return obj


def verify(path):
    path = Path(path)
    report = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=read_object)
    archive = path.with_suffix(".npz")
    require(sha256(archive.read_bytes()).hexdigest() == report["archive_sha256"], "NPZ digest mismatch")
    with np.load(archive, allow_pickle=False) as data:
        require(len(data.files) == len(set(data.files)), "Duplicate archive member")
        gate = audit(report, data)
    return {"source": report["source"], "gate": gate, "passed": all(gate.values())}


def protocol(results):
    require(len(results) == 2 and {row["source"] for row in results} == set(SOURCES),
            "The complete protocol requires one food and one letters result")
    return all(row["passed"] for row in results)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("reports", type=Path, nargs="+", help="One JSON receipt or both food.json and letters.json")
    paths = cli.parse_args().reports
    results = [verify(path) for path in paths]
    result = {"verified": results}
    if len(paths) > 1:
        result["protocol_passed"] = protocol(results)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
