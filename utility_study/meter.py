"""H2D score channel with buffered payload before eight logged probe frames.

Only record opens a device. Prefix selection happens offline. The unobserved
effect of a shorter probe phase on later timing is outside this experiment.
See METER.md for the split and audit boundaries.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
from threadpoolctl import threadpool_limits

from drift_study import meter as first, retest_meter as second
from drift_study.meter import SOURCES, ORDER, WINDOWS, PROBES, PAYLOAD, TEST, BATCH, KIB, BUFFER
from paired_study.external import inputs
from physical_study import audit, check_meter, timing
from physical_study.audit import _equal, _object, _require
from physical_study.common import CACHE, CAL, N_FIT as FIT, ROOT, digest


RECORDS = ROOT / ".research/utility/meter"
ZIP = ROOT / ".research/utility/meter-utility.zip"
SEEDS = (1030003, 1030021, 1030033, 1030051, 1030067)
SESSION = "utility_payload_first"
RANGES = {"food": (19300, 21860), "letters": (15000, 17560)}
ID_HASH = {"food": "844396725112464fe3b0785ad08b4e1f1026e2300e8ec07978a2e578c7d460ee",
           "letters": "be4c17117de0fedd0e65e4a52e106eafc1663742c635490203bf43a55a22cfac"}


def _seed(source, i, stage):
    _require(source in SOURCES and i in range(len(SEEDS)), "Invalid utility series")
    return [SEEDS[i], SOURCES.index(source), stage]


def meter_states(source, i):
    """Uniform over balanced sequences. No conditioning on first state or run lengths."""
    rng = np.random.default_rng(_seed(source, i, 0))
    return rng.permutation(np.repeat(np.array([0, 1], dtype=np.uint8), WINDOWS//2))


def probe_rows(source, i):
    """Exclude the probes of both earlier sessions on the same calibration block."""
    rng = np.random.default_rng(_seed(source, i, 1))
    prior = np.union1d(first.probe_rows(source, i), second.probe_rows(source, i))
    candidates = np.setdiff1d(np.arange(FIT), prior)
    _require(candidates.size == FIT-2*WINDOWS*PROBES, "Unexpected prior probe assignment")
    return rng.permutation(candidates)[:WINDOWS*PROBES].reshape(WINDOWS, PROBES)


def positions(source):
    """Disjoint from both previous two-scale sessions, shuffled within each repeat."""
    _require(source in SOURCES, "Unknown source")
    blocks = np.arange(*RANGES[source]).reshape(len(SEEDS), TEST)
    for previous in (first, second):
        _require(not np.intersect1d(blocks, previous.positions(source)).size, "Prior session overlap")
    return np.stack([np.random.default_rng(_seed(source, i, 2)).permutation(block)
                     for i, block in enumerate(blocks)])


def _reference(source, cache=None):
    """Check ID order and frozen head. Neither branch reads evaluation labels."""
    pos = positions(source)
    folder = audit.REFERENCE
    hashes = check_meter._read(folder / "release.json")["sha256"]
    key = f"paired_study/results/{source}"
    raw = (folder/f"{source}.json").read_bytes().replace(b"\r\n", b"\n")
    _equal(hashes[key+".json"], sha256(raw).hexdigest(), "Source report SHA-256")
    info = json.loads(raw, object_pairs_hook=_object)
    path = folder / f"{source}.npz"
    check_meter._check_file(path, hashes[key+".npz"])
    ids = np.random.default_rng(625007).permutation(info["queries"])[pos]
    _equal(ID_HASH[source], sha256(ids.astype("<i8").tobytes()).hexdigest(), "Held-out IDs")
    allocation = np.random.default_rng(220399).permutation(info["training_rows"])[:5*CAL]
    with np.load(path, allow_pickle=False) as data:
        cal = data["blocks"]
        _require(np.array_equal(cal, allocation.reshape(5, CAL)), "Calibration allocation")
        ref = dict(ids=ids, cal_ids=cal, cache=info["input_sha256"], teacher=data["validation/teacher"],
                   clean=data["clean/identity"][np.arange(5)[:, None], ids])
    if cache is not None:
        path = Path(cache) / f"{source}.npz"
        check_meter._check_file(path, ref["cache"])
        with np.load(path, allow_pickle=False) as data:
            blocks, train, query = inputs(data)
        _require(np.array_equal(blocks, cal), "Changed calibration split")
        ref["z"] = np.concatenate((np.stack(train), query[ids]), axis=1)
        for i, z in enumerate(ref["z"]):
            first._source_check(z, source, ref, i)
    return ref


def _design(source, i):
    order = [0, 1][::(-1)**(i+SOURCES.index(source))]
    levels = np.stack([timing.standards(4096, _seed(source, i, 3+k)) for k in range(2)])
    return meter_states(source, i), probe_rows(source, i), order, levels


def _acquire(meter, ref, i, design, transfer, clock):
    """Drive the original batch transfer routine in chronological order."""
    states, rows, order, levels = design
    z = ref["z"][i]
    raw = dict(z=z, ids=ref["ids"][i], cal_ids=ref["cal_ids"][i], probe_rows=rows, states=states)
    groups = {name: [None, None] for name in ("warmup", "pre", "post")}
    for k in order:
        groups["warmup"][k] = transfer(meter, levels[k, :4*BATCH], k, warmup=True)
        groups["pre"][k] = transfer(meter, levels[k], k)
    raw["calibration"], raw["calibration_wall_ns"] = transfer(meter, z[:CAL], 0)
    groups["payload"], groups["probes"] = [], []
    timeline = []
    origin = clock()
    for k, indices, block in zip(states, rows, z[CAL:].reshape(WINDOWS, PAYLOAD, -1), strict=True):
        start = clock()-origin
        groups["payload"].append(transfer(meter, block, k))
        # The last payload batch has synchronized. Always collect all eight probes.
        boundary = clock()-origin
        groups["probes"].append(transfer(meter, z[indices], k))
        timeline.append([start, boundary, clock()-origin])
    for k in reversed(order):
        groups["post"][k] = transfer(meter, levels[k], k)
    for name, result in groups.items():
        durations, wall = zip(*result, strict=True)
        raw[name], raw[name+"_wall_ns"] = np.stack(durations), np.stack(wall)
    return raw, timeline


def _check_timeline(raw, timeline, elapsed):
    """Each synchronized batch must fit inside the logged host interval for its phase."""
    _require(isinstance(timeline, list) and len(timeline) == WINDOWS, "Missing window timeline")
    previous = 0
    for j, entry in enumerate(timeline):
        _require(isinstance(entry, list) and len(entry) == 3 and all(type(t) is int for t in entry),
                 "Invalid host timestamps")
        start, boundary, end = entry
        _require(previous <= start < boundary < end <= elapsed*1e9, "Invalid window chronology")
        for group, duration in (("payload", boundary-start), ("probes", end-boundary)):
            _require(sum(map(int, raw[group+"_wall_ns"][j])) <= duration,
                     group+" batches exceed host interval")
        previous = end


def _series(source, i):
    return dict(session=SESSION, source=source, rep=i, seed=SEEDS[i], direction="h2d",
                window_order=["payload", "probes"], recorded_probes=PROBES)


def _collect(records, refs, runtime, transfer, clock):
    """Separate hardware adapter so synthetic fixtures require no module overrides."""
    hashes = {}
    with runtime.CudaMeter(BUFFER, BATCH) as meter:
        for s, i in ORDER:
            design = _design(s, i)
            path = records/f"{s}_h2d_{i}.npz"
            meta = dict(_series(s, i), cache=refs[s]["cache"], start_utc=runtime.now(),
                        before=runtime.device(), cuda_runtime=meter.version)
            _require("RTX 4080 SUPER" in meta["before"]["name"] and meter.version//1000 == 13,
                     "Unexpected GPU or runtime")
            meter.loop_check()
            raw, meta["window_times_ns"] = _acquire(meter, refs[s], i, design, transfer, clock)
            meter.loop_check()
            meta.update(end_utc=runtime.now(), after=runtime.device(), round_trip=True)
            with path.open("xb") as file:
                np.savez_compressed(file, **raw)
            _, details = second._decode(raw, i, design)
            log = path.with_suffix(".json")
            first._write(log, dict(meta, sha256=digest(path), **details))
            hashes[log.name] = digest(log)
            print("Recorded", path.name, flush=True)
    first._write(records/"manifest.json", hashes)


def record(records=RECORDS, cache=CACHE):
    records = Path(records)
    if records.exists() and any(records.iterdir()):
        raise FileExistsError("Use a fresh directory for the complete utility acquisition")
    _require(cache is not None, "Feature cache required")
    with threadpool_limits(limits=1):
        refs = {s: _reference(s, cache) for s in SOURCES}
    records.mkdir(parents=True, exist_ok=True)
    _collect(records, refs, timing, first._transfer, time.perf_counter_ns)
    return verify(records)


def _index(records):
    manifest = check_meter._read(records/"manifest.json")
    logs = [f"{s}_h2d_{i}.json" for s, i in ORDER]
    names = {"manifest.json", *logs, *(k.replace(".json", ".npz") for k in logs)}
    actual = {f.name for f in records.iterdir() if f.suffix in (".json", ".npz")}
    _require(list(manifest) == logs and actual == names, "Incomplete or reordered utility acquisition")
    index = {}
    previous = None
    for (s, i), name in zip(ORDER, logs, strict=True):
        check_meter._check_file(records/name, manifest[name])
        meta = check_meter._read(records/name)
        for key, value in _series(s, i).items():
            _equal(value, meta.get(key), name+"."+key)
        start, previous = check_meter._clock(meta, previous)
        index[s, i] = meta, (previous-start).total_seconds()
    return index


def _read(records, source, i, ref, index):
    meta, elapsed = index[source, i]
    path = records/f"{source}_h2d_{i}.npz"
    check_meter._check_file(path, meta["sha256"])
    _equal(ref["cache"], meta["cache"], "Feature digest")
    with np.load(path, allow_pickle=False) as file:
        _require(len(set(file.files)) == len(file.files), "Duplicate archive field")
        raw = dict(file)
    for key in ("ids", "cal_ids"):
        _require(raw[key].dtype.kind in "iu" and np.array_equal(raw[key], ref[key][i]), key)
    first._source_check(raw["z"], source, ref, i)
    if "z" in ref:
        _require(np.allclose(raw["z"], ref["z"][i], rtol=1e-10, atol=1e-10), "Feature cache scores")
    first._check_times(raw, elapsed)
    _check_timeline(raw, meta.get("window_times_ns"), elapsed)
    row, summary = second._decode(raw, i, _design(source, i), meta["scales"])
    for key, value in summary.items():
        _equal(value, meta[key], key)
    return dict(row, metadata=meta)


def runs(source, records=RECORDS):
    records = Path(records)
    index = _index(records)
    ref = _reference(source)
    for i in range(5):
        yield _read(records, source, i, ref, index)


def verify(records=RECORDS, cache=None):
    records = Path(records)
    index = _index(records)
    with threadpool_limits(limits=1):
        refs = {s: _reference(s, cache) for s in SOURCES}
        for source, i in ORDER:
            _read(records, source, i, refs[source], index)
    costs = [meta["cost"] for meta, _ in index.values()]
    return dict(records=len(index), test_rows=len(index)*TEST, feature_cache_checked=cache is not None,
                manifest_sha256=digest(records/"manifest.json"),
                cost={k: first._total(c[k] for c in costs) for k in costs[0]})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("record", "verify"))
    cli.add_argument("--records", type=Path, default=RECORDS)
    cli.add_argument("--cache", type=Path)
    cli.add_argument("--zip", type=Path, nargs="?", const=ZIP)
    args = cli.parse_args()
    if args.action == "record":
        result = record(args.records, args.cache or CACHE)
    else:
        result = verify(args.records, args.cache)
    if args.zip:
        result["zip_sha256"] = first._pack(args.records, args.zip)
    print(json.dumps(result, indent=2, allow_nan=False))
