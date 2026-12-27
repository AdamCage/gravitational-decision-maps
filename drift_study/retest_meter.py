"""Independent balanced H2D retest on the same within-repeat example sets.

Only record opens a device. All inputs to the adapter, including the scale
schedule, are explicit. The original acquisition module remains unchanged.
No held-out class labels are read. See RETEST_METER.md for the protocol.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from physical_study import check_meter, timing
from physical_study.audit import _equal, _require
from physical_study.common import CACHE, CAL, N_FIT as FIT, ROOT, digest, feature_digest
from . import meter as first
from .meter import SOURCES, ORDER, WINDOWS, PROBES, PAYLOAD, TEST, BATCH, KIB, BUFFER


RECORDS = ROOT / ".research/drift/retest_meter"
SEEDS = (986003, 986071, 986141, 986207, 986279)
SESSION = "balanced_retest"


def _seed(source, i, stage):
    _require(source in SOURCES and i in range(len(SEEDS)), "Invalid retest series")
    return [SEEDS[i], SOURCES.index(source), stage]


def meter_states(source, i):
    """Uniform over balanced sequences. No conditioning on first state or run lengths."""
    rng = np.random.default_rng(_seed(source, i, 0))
    return rng.permutation(np.repeat(np.array([0, 1], dtype=np.uint8), WINDOWS//2))


def probe_rows(source, i):
    """Select without replacement, excluding all probes used in the corresponding first run."""
    rng = np.random.default_rng(_seed(source, i, 1))
    candidates = np.setdiff1d(np.arange(FIT), first.probe_rows(source, i))
    return rng.permutation(candidates)[:WINDOWS*PROBES].reshape(WINDOWS, PROBES)


def _permutation(source):
    return np.stack([np.random.default_rng(_seed(source, i, 2)).permutation(TEST) for i in range(5)])


def positions(source):
    return np.take_along_axis(first.positions(source), _permutation(source), axis=1)


def _reorder(source, original):
    order = _permutation(source)
    result = original.copy()
    for key in ("ids", "clean"):
        result[key] = np.take_along_axis(original[key], order, axis=1)
    if "z" in original:
        z = original["z"]
        payload = np.take_along_axis(z[:, CAL:], order[:, :, None], axis=1)
        result["z"] = np.concatenate((z[:, :CAL], payload), axis=1)
    return result


def _reference(source, cache=None):
    """Reuse the pinned split and clean head, applying the same shuffle to every query field."""
    return _reorder(source, first._reference(source, cache))


def _design(source, i):
    order = [0, 1][::(-1)**(i+SOURCES.index(source))]
    levels = np.stack([timing.standards(4096, _seed(source, i, 3+k)) for k in range(2)])
    return meter_states(source, i), probe_rows(source, i), order, levels


def _acquire(meter, ref, i, design, transfer):
    """Drive the original batch transfer routine in chronological order."""
    states, rows, order, levels = design
    z = ref["z"][i]
    raw = dict(z=z, ids=ref["ids"][i], cal_ids=ref["cal_ids"][i], probe_rows=rows, states=states)
    groups = {name: [None, None] for name in ("warmup", "pre", "post")}
    for k in order:
        groups["warmup"][k] = transfer(meter, levels[k, :4*BATCH], k, warmup=True)
        groups["pre"][k] = transfer(meter, levels[k], k)
    raw["calibration"], raw["calibration_wall_ns"] = transfer(meter, z[:CAL], 0)
    groups["probes"], groups["payload"] = [], []
    for k, indices, block in zip(states, rows, z[CAL:].reshape(WINDOWS, PAYLOAD, -1), strict=True):
        groups["probes"].append(transfer(meter, z[indices], k))
        groups["payload"].append(transfer(meter, block, k))
    for k in reversed(order):
        groups["post"][k] = transfer(meter, levels[k], k)
    for name, result in groups.items():
        durations, wall = zip(*result, strict=True)
        raw[name], raw[name+"_wall_ns"] = np.stack(durations), np.stack(wall)
    return raw


def _decode(raw, i, design, stored=None):
    states, rows, order, levels = design
    _require(raw["states"].dtype == np.uint8 and np.array_equal(raw["states"], states),
             "Retest state schedule")
    _require(raw["probe_rows"].dtype.kind in "iu" and np.array_equal(raw["probe_rows"], rows),
             "Retest probe assignment")
    scales = [first._scale(levels[k], raw["pre"][k], raw["post"][k],
                           None if stored is None else stored[k]) for k in range(2)]
    def decode(values, k):
        return (values-scales[k]["offset"])/scales[k]["slope"]
    z = raw["z"]
    pz = z[rows]
    px = np.stack([decode(a, k) for a, k in zip(raw["probes"], states, strict=True)])
    q = np.vstack([decode(a, k) for a, k in zip(raw["payload"], states, strict=True)])
    x = np.vstack((decode(raw["calibration"], 0), q))
    _require(np.isfinite(x).all() and np.isfinite(px).all(), "Nonfinite retest scores")
    summary = dict(scales=scales, preamble_order=order, scale_kib=list(KIB),
                   cost=first._cost(z, pz, states, levels),
                   outgoing_sha256=feature_digest(z), received_sha256=feature_digest(x),
                   probe_outgoing_sha256=feature_digest(pz), probe_received_sha256=feature_digest(px))
    return dict(rep=i, z=z, x=x, probe_z=pz, probe_x=px, states=states, ids=raw["ids"]), summary


def _series(source, i):
    return dict(session=SESSION, source=source, rep=i, seed=SEEDS[i], direction="h2d")


def _collect(records, refs, runtime, transfer):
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
            raw = _acquire(meter, refs[s], i, design, transfer)
            meter.loop_check()
            meta.update(end_utc=runtime.now(), after=runtime.device(), round_trip=True)
            with path.open("xb") as file:
                np.savez_compressed(file, **raw)
            _, details = _decode(raw, i, design)
            log = path.with_suffix(".json")
            first._write(log, dict(meta, sha256=digest(path), **details))
            hashes[log.name] = digest(log)
            print("Recorded", path.name, flush=True)
    first._write(records/"manifest.json", hashes)


def record(records=RECORDS, cache=CACHE):
    records = Path(records)
    if records.exists() and any(records.iterdir()):
        raise FileExistsError("Use a fresh directory for the complete retest")
    _require(cache is not None, "Feature cache required")
    with threadpool_limits(limits=1):
        refs = {s: _reference(s, cache) for s in SOURCES}
    records.mkdir(parents=True, exist_ok=True)
    _collect(records, refs, timing, first._transfer)
    return verify(records)


def _index(records):
    manifest = check_meter._read(records/"manifest.json")
    logs = [f"{s}_h2d_{i}.json" for s, i in ORDER]
    names = {"manifest.json", *logs, *(k.replace(".json", ".npz") for k in logs)}
    actual = {f.name for f in records.iterdir() if f.suffix in (".json", ".npz")}
    _require(list(manifest) == logs and actual == names, "Incomplete or reordered retest")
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
    row, summary = _decode(raw, i, _design(source, i), meta["scales"])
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
    cli.add_argument("--zip", type=Path)
    args = cli.parse_args()
    if args.action == "record":
        result = record(args.records, args.cache or CACHE)
    else:
        result = verify(args.records, args.cache)
    if args.zip:
        result["zip_sha256"] = first._pack(args.records, args.zip)
    print(json.dumps(result, indent=2, allow_nan=False))
