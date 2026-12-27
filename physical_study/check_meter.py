"""Verify timing.py records, reported decisions and the TIMING.md pass criteria offline.

No CUDA calls. Rebuild the small profile bank directly from pairs, without fitting
the other classifiers. The decision audit checks the retained comparators. Files
can establish consistency, not hardware provenance or unrecorded warm-ups.
"""
import argparse
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from paired_study.verify_external import ORDER, parameter_bytes
from . import audit
from .audit import _equal, _object, _require
from .stats import diagnostics


# Fixed here so changes to the acquisition code cannot silently change this check.
SOURCES = {"letters": 47, "food": 101}
SEEDS = (625241, 625277, 625301, 625319, 625351)
DIRECTIONS = ("h2d", "d2h")
CAL, FIT, TEST = 1280, 1024, 1024
KEYS = {"us", "z", "ids", "labels", "cal_ids", "pre", "post",
        "wall_ns", "pre_wall_ns", "post_wall_ns"}


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_object)


def _check_file(path, expected):
    with path.open("rb") as file:
        _require(hashlib.file_digest(file, "sha256").hexdigest() == expected,
                 f"{path.name} SHA-256 mismatch")


def _hash(a):
    return hashlib.sha256(a.astype("<f8", copy=False).tobytes(order="C")).hexdigest()


def _reference(name, cache):
    folder = audit.REFERENCE
    hashes = _read(folder / "release.json")["sha256"]
    path = folder / (name + ".json")
    key = f"paired_study/results/{name}"
    if key + ".json" in hashes:
        # The release hashes Git blobs. A checkout can translate LF to CRLF.
        content = path.read_bytes().replace(b"\r\n", b"\n")
        _require(hashlib.sha256(content).hexdigest() == hashes[key + ".json"],
                 f"{path.name} Git text SHA-256 mismatch")
    info = _read(path)
    _check_file(path.with_suffix(".npz"), hashes[key + ".npz"])
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as data:
        labels, cal = data["labels"], data["blocks"]
        clean, teacher = data["clean/identity"], data["validation/teacher"]
    allocation = np.random.default_rng(220399).permutation(info["training_rows"])[:5 * CAL]
    ids = np.random.default_rng(625007).permutation(len(labels))[:5 * TEST].reshape(5, TEST)
    _require(np.array_equal(cal, allocation.reshape(5, CAL)), "Calibration allocation")
    ref = dict(cache=info["input_sha256"], cal_ids=cal, ids=ids, labels=labels[ids],
               clean=clean[np.arange(5)[:, None], ids], teacher=teacher)
    if cache is not None:
        from paired_study.external import inputs
        path = Path(cache) / (name + ".npz")
        _check_file(path, ref["cache"])
        with np.load(path, allow_pickle=False) as data:
            order, z, query = inputs(data)
            _require(np.array_equal(order, cal) and np.array_equal(data["y_test"], labels),
                     "Feature cache labels or split")
        ref["z"] = np.concatenate((np.stack(z), query[ids]), axis=1)
    return ref


def _clock(meta, previous):
    start, end = (datetime.fromisoformat(meta[k]) for k in ("start_utc", "end_utc"))
    _require(start.utcoffset() == end.utcoffset() == timedelta(0) and start < end
             and (previous is None or start >= previous), "Invalid acquisition order or UTC interval")
    _require(meta["round_trip"] is True and type(meta["cuda_runtime"]) is int
             and meta["cuda_runtime"] // 1000 == 13, "Missing round trip or wrong CUDA runtime")
    for k in ("before", "after"):
        _require("RTX 4080 SUPER" in meta[k]["name"], "Unexpected device")
    return start, end


def _measurements(data, d, elapsed):
    _require(set(data) == KEYS, "Unexpected raw archive members")
    z = data["z"]
    _require(z.shape == (CAL + TEST, d) and z.dtype == np.float64 and np.isfinite(z).all()
             and np.max(np.abs(z)) <= 10 and np.max(np.abs(z.mean(1))) <= 1e-10
             and np.max(np.abs((z * z).mean(1) - 1)) <= 1e-10, "Invalid outgoing scores")
    wall = 0
    for key in ("pre", "us", "post"):
        a = data[key]
        w = data["wall_ns" if key == "us" else key + "_wall_ns"]
        shape = z.shape if key == "us" else (4096,)
        _require(a.shape == shape and a.dtype == np.float64 and np.isfinite(a).all()
                 and a.min() >= 0, f"Invalid {key} durations")
        # cudaEventElapsedTime writes float32 milliseconds. The recorder
        # multiplies by 1000 in float64 to store microseconds.
        _require(np.array_equal(a, (a / 1000).astype("f4").astype("f8") * 1000),
                 f"{key} durations incompatible with recorded event precision")
        _require(w.shape == ((a.size + 255) // 256,) and w.dtype == np.int64 and w.min() > 0,
                 f"Invalid {key} batch clock")
        wall += sum(map(int, w))
    _require(wall * 1e-9 <= elapsed, "Batches exceed acquisition interval")


def _decode(data, seed, scale):
    levels = np.linspace(-8., 8., 32)
    rng = np.random.default_rng(seed + 43)
    ref = rng.permutation(np.tile(levels, 128))
    def line(us):
        med = np.array([np.median(us[ref == value]) for value in levels])
        slope = levels @ (med - med.mean()) / (levels @ levels)
        _require(slope > 0, "Nonpositive scale")
        return float(slope), float(med.mean() - slope * levels.mean())
    s, b = line(data["pre"])
    so, bo = line(data["post"])
    for key, value in dict(slope=s, offset=b, end_slope=so, end_offset=bo).items():
        _equal(value, scale[key], key)
    # After validating the fit with the explicit OLS formula, keep the exact
    # recorded float bits so different LAPACK builds do not perturb the digest.
    s, b = scale["slope"], scale["offset"]
    z = data["z"]
    sizes = np.rint(131072 * (11 + z)).astype(np.int64)
    q = sizes / 131072. - 11.
    expected = dict(slope=s, offset=b, end_slope=so, end_offset=bo,
                    ideal_max_error=float(np.max(abs(q - z))),
                    payload_bytes=int(sizes.sum()),
                    batch_wall_seconds=float(data["wall_ns"].sum() * 1e-9))
    for key in ("pre", "post"):
        expected[key + "_reference_mae"] = float(np.mean(abs((data[key] - b) / s - ref)))
    _equal(expected, scale, "scale")
    return (data["us"] - b) / s, q


def _profile(z, x):
    """Reconstruct rays one training pair at a time and score candidate inverses."""
    d = z.shape[1]
    bank = np.zeros((d, d))
    for e in x[:FIT] - z[:FIT]:
        i = abs(e).argmax()
        if abs(e[i]) > .25:
            bank[i] += e[i] * e
    peak = bank.diagonal().copy()
    bank[abs(bank) < peak[:, None] * .025] = 0
    total = bank.sum(1)
    keep = abs(total) > .05 * peak
    bank = bank[keep] / total[keep, None]
    corrected = x[FIT:].copy()
    if len(bank):
        # Resolve floating-point ties with the registered expanded objective.
        # Independently check this against every explicitly restored vector.
        s = corrected.sum(1, keepdims=True)
        excess = np.einsum("ij,ij->i", corrected, corrected)[:, None] - d
        norm = np.einsum("ij,ij->i", bank, bank)
        score = abs(excess + s * (s * norm - 2 * (corrected @ bank.T)))
        for row, a, cost in zip(corrected, s.ravel(), score, strict=True):
            if abs(a) > .1:
                options = row - a * bank
                direct = abs((options * options).sum(1) - d)
                pick = cost.argmin()
                scale = d + row @ row + a*a*norm
                error = 16*d*np.finfo(float).eps*scale
                _require(np.all(abs(cost-direct) <= error), "Invalid expanded objective")
                other = direct.argmin()
                _require(direct[pick] <= direct[other] + error[pick] + error[other],
                         "Non-minimal recovered norm residual")
                row[:] = options[pick]
    return len(bank), corrected


def _methods(methods, count, d):
    """Verify all finalists before trusting validation ties or the 1 MiB cut."""
    order = ORDER if count else tuple(k for k in ORDER if k != "student") + ("student",)
    _require(tuple(methods) == order + ("range_reject",), "Wrong finalist roster or tie order")
    sizes = {}
    for name, row in methods.items():
        config = row["config"]
        if name == "range_reject":
            _equal({"bound": float(np.sqrt(d - 1))}, config, "range_reject.config")
            size = 8
        elif name == "student" and not count:
            _equal({"unavailable": True}, config, "student.config")
            size = 8
        else:
            size = parameter_bytes(name, config, sizes, d, count)
        _equal(size, row["bytes"], name + ".bytes")
        sizes[name] = size
    _equal(count, methods["profile"]["config"]["profiles"], "profile.config.profiles")


def _replay(data, run, seed, ref, i, decisions):
    z = data["z"]
    for key in ("ids", "labels", "cal_ids"):
        _require(data[key].dtype.kind in "iu" and np.array_equal(data[key], ref[key][i]), key)
    _require(data["labels"].dtype == np.uint8, "Unexpected label dtype")
    if "z" in ref:
        _require(np.allclose(z, ref["z"][i], rtol=1e-10, atol=1e-10), "Feature cache scores")
    # v0.14.0 observe(..., kind="clean") still converts to float16.
    _require(np.array_equal(z[CAL:].astype(np.float16).argmax(1), ref["clean"][i])
             and np.array_equal(z[FIT:CAL].argmax(1), ref["teacher"][i]), "Source head mismatch")
    x, q = _decode(data, seed, run["scale"])
    _require(_hash(z) == run["outgoing_sha256"] and _hash(x) == run["received_sha256"],
             "Outgoing or decoded score SHA-256")
    count, corrected = _profile(z, x)
    d = z.shape[1]
    _equal(count, run["profiles"], "profiles")
    _methods(run["methods"], count, d)
    _equal(diagnostics(z[CAL:], x[CAL:], corrected[CAL - FIT:]), run["diagnostics"], "diagnostics")
    reject = np.where(abs(x) > np.sqrt(d - 1) + 1e-9, 0., x)
    expected = {"ids": data["ids"], "labels": data["labels"], "blocks": np.arange(TEST) // 32,
                "test/clean": z[CAL:].argmax(1), "test/quant": q[CAL:].argmax(1),
                "val/teacher": z[FIT:CAL].argmax(1)}
    # Clean standardized scores always lie below the amplitude gate.
    expected["test/clean_profile"] = expected["test/clean"]
    for name, a in (("identity", x[FIT:]), ("range_reject", reject[FIT:]), ("profile", corrected)):
        expected["val/" + name] = a[:CAL - FIT].argmax(1)
        key = "raw" if name == "identity" else name
        expected["test/" + key] = a[CAL - FIT:].argmax(1)
    for key, row in expected.items():
        _require(np.array_equal(decisions[key][i], row), f"Replay mismatch in {key}")


def _gate(report):
    gate = {}
    for name in ("selected", "raw"):
        c = report["contrasts"][name]
        gate[name] = c["delta_pp"] >= 1 and c["ci95_pp"][0] > 0 and c["paired2_ci95_pp"][0] > 0
    a = report["accuracy"]
    gate["clean"] = a["clean"] - a["clean_profile"] <= .003
    gate["memory"] = all(run["methods"]["profile"]["bytes"] <= 2**20 for run in report["runs"])
    return dict(criteria=gate, passed=all(gate.values()))


def verify(records, reports, cache=None):
    """Check all twenty recordings in acquisition order against four reports."""
    records, reports = Path(records), Path(reports)
    previous = None
    channels, decisions, checks = {}, {}, {}
    names = tuple(SOURCES)
    expected = {f"{s}_{k}_{i}{ext}" for s in names for k in DIRECTIONS
                for i in range(len(SEEDS)) for ext in (".json", ".npz")}
    actual = {p.name for p in records.iterdir() if p.suffix in (".json", ".npz")}
    _require(actual == expected, "Expected exactly the twenty timing JSON/NPZ pairs")
    with threadpool_limits(limits=1):
        refs = {s: _reference(s, cache) for s in names}
        for s in names:
            for k in DIRECTIONS:
                key = f"{s}_{k}"
                path = reports / (key + ".json")
                report = _read(path)
                _require(report["source"] == s and report["channel"] == k
                         and len(report["runs"]) == 5, "Channel or repetition count")
                audit.verify(path)
                channels[key] = report
                with np.load(path.with_suffix(".npz"), allow_pickle=False) as file:
                    decisions[key] = dict(file)
                checks[key] = _gate(report)
        for i, seed in enumerate(SEEDS):
            for s in names[::(-1) ** i]:
                outgoing = None
                for k in DIRECTIONS[::(-1) ** (i + names.index(s))]:
                    key = f"{s}_{k}"
                    path = records / f"{key}_{i}.npz"
                    run = channels[key]["runs"][i]
                    meta = _read(path.with_suffix(".json"))
                    _equal(meta, run["record"], path.name)
                    _require((meta["source"], meta["direction"], meta["seed"], meta["cache"])
                             == (s, k, seed, refs[s]["cache"]), f"Metadata mismatch {path.name}")
                    _check_file(path, meta["sha256"])
                    start, previous = _clock(meta, previous)
                    with np.load(path, allow_pickle=False) as archive:
                        _require(len(archive.files) == len(KEYS), "Wrong raw member count")
                        data = dict(archive)
                    _measurements(data, SOURCES[s], (previous - start).total_seconds())
                    _replay(data, run, seed, refs[s], i, decisions[key])
                    _require(outgoing is None or outgoing == run["outgoing_sha256"],
                             "Different outgoing scores across directions")
                    outgoing = run["outgoing_sha256"]
    return dict(records=len(expected) // 2, feature_cache_checked=cache is not None,
                conditions=checks, primary_passed=all(checks[s + "_h2d"]["passed"] for s in names),
                both_directions_passed=all(v["passed"] for v in checks.values()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--reports", type=Path, required=True)
    cli.add_argument("--cache", type=Path, help="Optional original feature cache for source-head replay")
    args = cli.parse_args()
    print(json.dumps(verify(args.records, args.reports, args.cache), indent=2, allow_nan=False))
