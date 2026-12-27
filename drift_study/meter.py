"""Two-scale H2D duration channel. Only the record command uses a GPU.

The transmitter and time decoder know the encoding scale. State, calibration
metadata, probes' indices and clean queries must stay out of receiver features.
See METER.md for the split, accounting and offline verification boundaries.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
from threadpoolctl import threadpool_limits

from adaptive_study.fresh import _pack, _write
from paired_study.external import inputs
from physical_study import audit, check_meter, timing
from physical_study.audit import _equal, _object, _require
from physical_study.common import CACHE, CAL, N_FIT as FIT, ROOT, digest, feature_digest
from . import streams


RECORDS = ROOT / ".research/drift/meter"
SOURCES = ("letters", "food")
SEEDS = (965111, 965173, 965239, 965303, 965381)
ORDER = tuple((s, i) for i in range(5) for s in SOURCES[::(-1)**i])
WINDOWS, PROBES, PAYLOAD = 16, 8, 32
TEST, BATCH, KIB = WINDOWS*PAYLOAD, 256, (128, 16)
BUFFER = 3*1024**2
RANGES = {"food": ((5120, 7680),), "letters": ((10720, 13120), (14144, 14304))}
ID_HASH = {"food": "42f152fcb15348cc7701599a70cb1cbb4aaa908e69f35253f7df6c63cb1b1f01",
           "letters": "96140cb1a3bc1d49e83e9906ef0b61eb92abacacfafb07da0154b54d417f9aa9"}


def positions(source):
    """First unused permutation positions after the previous measured panels."""
    _require(source in SOURCES, "Unknown source")
    return np.concatenate([np.arange(a, b) for a, b in RANGES[source]]).reshape(5, TEST)


def probe_rows(source, rep):
    """An independent stream for distinct retransmissions of training pairs."""
    _require(source in SOURCES and rep in range(5), "Invalid probe block")
    return streams.stream(source, rep, 90).permutation(FIT)[:WINDOWS*PROBES].reshape(WINDOWS, PROBES)


def _source_check(z, source, ref, i):
    _require(z.shape == (CAL+TEST, check_meter.SOURCES[source]) and z.dtype == np.float64
             and np.isfinite(z).all() and np.max(abs(z)) <= 10
             and np.max(abs(z.mean(1))) <= 1e-10
             and np.max(abs((z*z).mean(1)-1)) <= 1e-10, "Invalid source scores")
    _require(np.array_equal(z[CAL:].astype("f2").argmax(1), ref["clean"][i])
             and np.array_equal(z[FIT:CAL].argmax(1), ref["teacher"][i]), "Source head mismatch")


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
            _source_check(z, source, ref, i)
    return ref


def _design(source, i):
    states = np.asarray(streams.meter_states(source, i))
    _require(states.shape == (WINDOWS,) and states.dtype.kind in "iu" and
             np.isin(states, [0, 1]).all() and states.sum() == 8, "Scale schedule")
    rows = probe_rows(source, i)
    _require(np.unique(rows).size == WINDOWS*PROBES and rows.min() >= 0 and rows.max() < FIT,
             "Probe assignment")
    # Counterbalance preamble order across sources and repeats. Reverse at the end.
    order = [0, 1][::(-1)**(i+SOURCES.index(source))]
    levels = np.stack([timing.standards(4096, SEEDS[i]+43+k) for k in range(2)])
    return states.astype(np.uint8), rows, order, levels


def _transfer(meter, values, k, warmup=False):
    sizes = timing.encode(values, KIB[k]).ravel()
    durations, wall = np.empty(len(sizes)), []
    for j in range(0, len(sizes), BATCH):
        group = sizes[j:j+BATCH]
        durations[j:j+len(group)], ns = meter.measure(group, False)
        wall.append(ns)
        if not warmup:
            time.sleep(.003)
    return durations.reshape(values.shape), np.asarray(wall, dtype=np.int64)


def _acquire(meter, source, i, ref):
    states, rows, order, levels = _design(source, i)
    z = ref["z"][i]
    raw = dict(z=z, ids=ref["ids"][i], cal_ids=ref["cal_ids"][i], probe_rows=rows, states=states)
    groups = {name: [None]*2 for name in ("warmup", "pre", "post")}
    for k in order:
        groups["warmup"][k] = _transfer(meter, levels[k, :4*BATCH], k, warmup=True)
        groups["pre"][k] = _transfer(meter, levels[k], k)
    raw["calibration"], raw["calibration_wall_ns"] = _transfer(meter, z[:CAL], 0)
    groups["probes"], groups["payload"] = [], []
    for k, index, block in zip(states, rows, z[CAL:].reshape(WINDOWS, PAYLOAD, -1), strict=True):
        # The probe batch is synchronized before the first payload transfer.
        groups["probes"].append(_transfer(meter, z[index], k))
        groups["payload"].append(_transfer(meter, block, k))
    for k in reversed(order):
        groups["post"][k] = _transfer(meter, levels[k], k)
    for name, result in groups.items():
        durations, wall = zip(*result, strict=True)
        raw[name], raw[name+"_wall_ns"] = np.stack(durations), np.stack(wall)
    return raw


def _cost(z, probes, states, levels):
    """Account for requested DMA lengths, including both diagnostic round trips."""
    def count(values, scales, frames):
        lengths = np.rint((11.+values)*1024*np.asarray(scales))
        return dict(frames=frames, transfers=values.size, bytes=int(lengths.sum()))
    scales = np.asarray(KIB)
    active = scales[states, None, None]
    cost = dict(calibration=count(z[:CAL], KIB[0], CAL),
                probes=count(probes, active, WINDOWS*PROBES),
                payload=count(z[CAL:].reshape(WINDOWS, PAYLOAD, -1), active, TEST),
                warmup=count(levels[:, :4*BATCH], scales[:, None], 0),
                preamble=count(levels, scales[:, None], 0),
                postamble=count(levels, scales[:, None], 0))
    # CudaMeter.loop_check uses two patterns in each direction, twice per series.
    cost["diagnostic_h2d"] = dict(frames=0, transfers=4, bytes=4*BUFFER)
    cost["all_h2d"] = _total(cost.values())
    cost["diagnostic_d2h"] = cost["diagnostic_h2d"].copy()
    cost["total"] = _total((cost["all_h2d"], cost["diagnostic_d2h"]))
    return cost


def _total(rows):
    rows = list(rows)
    return {key: sum(row[key] for row in rows) for key in ("frames", "transfers", "bytes")}


def _scale(levels, pre, post, stored=None):
    """A signed postamble slope diagnoses drift and never changes the decoder."""
    grid = np.linspace(-8., 8., 32)
    def medians(t):
        return np.array([np.median(t[levels == u]) for u in grid])
    if stored is None:
        s, b = timing.calibration(levels, pre)
        end_s, end_b = np.polyfit(grid, medians(post), 1)
    else:
        def line(t):
            y = medians(t)
            slope = grid @ (y-y.mean()) / (grid @ grid)
            return float(slope), float(y.mean()-slope*grid.mean())
        s, b = line(pre)
        end_s, end_b = line(post)
        for key, value in dict(slope=s, offset=b, end_slope=end_s, end_offset=end_b).items():
            _equal(value, stored[key], "Calibration "+key)
        # Reuse the archived low bits after checking the independent OLS formula.
        s, b, end_s, end_b = (stored[key] for key in ("slope", "offset", "end_slope", "end_offset"))
    _require(s > 0 and np.isfinite([s, b, end_s, end_b]).all(), "Invalid time calibration")
    return dict(slope=float(s), offset=float(b), end_slope=float(end_s), end_offset=float(end_b),
                pre_reference_mae=float(abs((pre-b)/s-levels).mean()),
                post_reference_mae=float(abs((post-b)/s-levels).mean()))


def _decode(raw, source, i, stored=None):
    states, rows, order, levels = _design(source, i)
    _require(np.array_equal(raw["states"], states) and raw["states"].dtype == np.uint8,
             "Changed scale schedule")
    _require(raw["probe_rows"].dtype.kind in "iu" and np.array_equal(raw["probe_rows"], rows),
             "Changed probe assignment")
    scales = [_scale(levels[k], raw["pre"][k], raw["post"][k],
                     None if stored is None else stored[k]) for k in range(2)]
    slopes = np.array([a["slope"] for a in scales])
    offsets = np.array([a["offset"] for a in scales])
    z, probes = raw["z"], raw["z"][rows]
    a, b = slopes[states, None, None], offsets[states, None, None]
    calibration = (raw["calibration"]-offsets[0])/slopes[0]
    probe_x = (raw["probes"]-b)/a
    queries = (raw["payload"]-b)/a
    x = np.concatenate((calibration, queries.reshape(TEST, -1)))
    _require(np.isfinite(x).all() and np.isfinite(probe_x).all(), "Nonfinite decoded input")
    summary = dict(scales=scales, preamble_order=order, scale_kib=list(KIB),
                   cost=_cost(z, probes, states, levels),
                   outgoing_sha256=feature_digest(z), received_sha256=feature_digest(x),
                   probe_outgoing_sha256=feature_digest(probes), probe_received_sha256=feature_digest(probe_x))
    return dict(rep=i, z=z, x=x, probe_z=probes, probe_x=probe_x, states=states, ids=raw["ids"]), summary


def _capture(meter, source, i, ref, path):
    meta = dict(source=source, rep=i, seed=SEEDS[i], direction="h2d", cache=ref["cache"],
                start_utc=timing.now(), before=timing.device(), cuda_runtime=meter.version)
    _require("RTX 4080 SUPER" in meta["before"]["name"] and meter.version//1000 == 13,
             "Unexpected GPU or runtime")
    meter.loop_check()
    raw = _acquire(meter, source, i, ref)
    meter.loop_check()
    meta.update(end_utc=timing.now(), after=timing.device(), round_trip=True)
    with path.open("xb") as f:
        np.savez_compressed(f, **raw)
    _, summary = _decode(raw, source, i)
    _write(path.with_suffix(".json"), dict(meta, sha256=digest(path), **summary))


def record(records=RECORDS, cache=CACHE):
    """Acquire one complete schedule without substituting individual runs."""
    records = Path(records)
    if records.exists() and any(records.iterdir()):
        raise FileExistsError("Use a fresh directory for a full acquisition")
    _require(cache is not None, "Feature cache required")
    with threadpool_limits(limits=1):
        refs = {s: _reference(s, cache) for s in SOURCES}
    records.mkdir(parents=True, exist_ok=True)
    hashes = {}
    with timing.CudaMeter(BUFFER, BATCH) as meter:
        for source, i in ORDER:
            path = records / f"{source}_h2d_{i}.npz"
            _capture(meter, source, i, refs[source], path)
            log = path.with_suffix(".json")
            hashes[log.name] = digest(log)
            print("Recorded", path.name, flush=True)
    _write(records/"manifest.json", hashes)
    return verify(records)


def _index(records):
    manifest = check_meter._read(records/"manifest.json")
    logs = [f"{s}_h2d_{i}.json" for s, i in ORDER]
    names = {"manifest.json", *logs, *(k.replace(".json", ".npz") for k in logs)}
    actual = {f.name for f in records.iterdir() if f.suffix in (".json", ".npz")}
    _require(list(manifest) == logs and actual == names, "Incomplete or reordered acquisition")
    index = {}
    previous = None
    for (s, i), name in zip(ORDER, logs, strict=True):
        check_meter._check_file(records/name, manifest[name])
        meta = check_meter._read(records/name)
        for key, value in dict(source=s, seed=SEEDS[i], direction="h2d", rep=i).items():
            _equal(value, meta[key], name+"."+key)
        start, previous = check_meter._clock(meta, previous)
        index[s, i] = meta, (previous-start).total_seconds()
    return index


def _check_times(raw, elapsed):
    d = raw["z"].shape[1]
    shapes = dict(warmup=(2, 4*BATCH), pre=(2, 4096), post=(2, 4096), calibration=(CAL, d),
                  probes=(WINDOWS, PROBES, d), payload=(WINDOWS, PAYLOAD, d))
    keys = {"z", "ids", "cal_ids", "probe_rows", "states"} | set(shapes)
    keys.update(k+"_wall_ns" for k in shapes)
    _require(set(raw) == keys, "Unexpected archive fields")
    total = 0
    for key, shape in shapes.items():
        a, w = raw[key], raw[key+"_wall_ns"]
        _require(a.shape == shape and a.dtype == np.float64 and np.isfinite(a).all() and a.min() >= 0
                 and np.array_equal(a, (a/1000).astype("f4").astype("f8")*1000), key+" event times")
        front = () if key == "calibration" else shape[:1]
        n = a.size if not front else a.size//shape[0]
        _require(w.shape == front+((n+BATCH-1)//BATCH,) and w.dtype == np.int64 and w.min() > 0,
                 key+" batch times")
        total += sum(map(int, w.ravel()))
    _require(total*1e-9 <= elapsed, "Batches exceed acquisition interval")


def _read(records, source, i, ref, index):
    meta, elapsed = index[source, i]
    path = records / f"{source}_h2d_{i}.npz"
    check_meter._check_file(path, meta["sha256"])
    _equal(ref["cache"], meta["cache"], "Feature digest")
    with np.load(path, allow_pickle=False) as file:
        _require(len(set(file.files)) == len(file.files), "Duplicate archive field")
        raw = dict(file)
    for key in ("ids", "cal_ids"):
        _require(raw[key].dtype.kind in "iu" and np.array_equal(raw[key], ref[key][i]), key)
    _source_check(raw["z"], source, ref, i)
    if "z" in ref:
        _require(np.allclose(raw["z"], ref["z"][i], rtol=1e-10, atol=1e-10), "Feature cache scores")
    _check_times(raw, elapsed)
    row, summary = _decode(raw, source, i, meta["scales"])
    for key, value in summary.items():
        _equal(value, meta[key], key)
    return dict(row, metadata=meta)


def runs(source, records=RECORDS):
    """Yield calibration then payload in z and x, with probes indexed by window."""
    records = Path(records)
    index = _index(records)
    ref = _reference(source)
    for i in range(5):
        yield _read(records, source, i, ref, index)


def verify(records=RECORDS, cache=None):
    """Offline replay. Optional original feature cache validates every clean score."""
    records = Path(records)
    index = _index(records)
    with threadpool_limits(limits=1):
        refs = {s: _reference(s, cache) for s in SOURCES}
        for source, i in ORDER:
            _read(records, source, i, refs[source], index)
    costs = [meta["cost"] for meta, _ in index.values()]
    return dict(records=len(index), test_rows=len(index)*TEST, feature_cache_checked=cache is not None,
                manifest_sha256=digest(records/"manifest.json"),
                cost={k: _total(cost[k] for cost in costs) for k in costs[0]})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("record", "verify"))
    cli.add_argument("--records", type=Path, default=RECORDS)
    cli.add_argument("--cache", type=Path, help="Record from or verify against a feature cache")
    cli.add_argument("--zip", type=Path, help="Package verified files under a new name")
    args = cli.parse_args()
    if args.action == "record":
        result = record(args.records, args.cache or CACHE)
    else:
        result = verify(args.records, args.cache)
    if args.zip:
        result["zip_sha256"] = _pack(args.records, args.zip)
    print(json.dumps(result, indent=2, allow_nan=False))
