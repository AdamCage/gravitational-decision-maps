"""Fresh H2D duration measurements for DESIGN.md. Only 'record' uses CUDA.

The files contain no evaluation labels. Decoding uses the preamble, never the
postamble. The offline verifier checks recorded values and provenance fields,
not the physical origin of the times. Pin its manifest SHA-256 with the results.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import numpy as np
from threadpoolctl import threadpool_limits

from paired_study.external import inputs
from physical_study import audit, check_meter, timing
from physical_study.audit import _equal, _require
from physical_study.common import CACHE, CAL, N_FIT as FIT, ROOT, digest, feature_digest


RECORDS = ROOT / ".research/adaptive/fresh"
SOURCES = ("letters", "food")
SEEDS = (936101, 936163, 936227, 936283, 936347)
OFFSET, TEST, BLOCK = 14500, 768, 32
ORDER = tuple((s, i) for i in range(len(SEEDS)) for s in SOURCES[::(-1)**i])


def _write(path, obj):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def _reference(source, cache=None, labels=False):
    """Reconstruct only the prescribed split. Never read test labels during acquisition."""
    _require(source in SOURCES, "Unknown source")
    folder = audit.REFERENCE
    hashes = check_meter._read(folder / "release.json")["sha256"]
    key = f"paired_study/results/{source}"
    info_path = folder / f"{source}.json"
    raw = info_path.read_bytes().replace(b"\r\n", b"\n")
    _require(sha256(raw).hexdigest() == hashes[key+".json"], "Source report SHA-256")
    info = json.loads(raw, object_pairs_hook=audit._object)
    path = folder / f"{source}.npz"
    check_meter._check_file(path, hashes[key+".npz"])
    order = np.random.default_rng(625007).permutation(info["queries"])
    ids = order[OFFSET:OFFSET+5*TEST].reshape(5, TEST)
    allocation = np.random.default_rng(220399).permutation(info["training_rows"])[:5*CAL]
    with np.load(path, allow_pickle=False) as data:
        cal = data["blocks"]
        _require(np.array_equal(cal, allocation.reshape(5, CAL)), "Calibration allocation")
        ref = dict(ids=ids, cal_ids=cal, cache=info["input_sha256"], teacher=data["validation/teacher"],
                   clean=data["clean/identity"][np.arange(5)[:, None], ids])
        if labels:
            ref["labels"] = data["labels"][ids]
    if cache is not None:
        feature_path = Path(cache) / f"{source}.npz"
        check_meter._check_file(feature_path, ref["cache"])
        with np.load(feature_path, allow_pickle=False) as data:
            blocks, train, query = inputs(data)
        _require(np.array_equal(blocks, cal), "Changed calibration split")
        ref["z"] = np.concatenate((np.stack(train), query[ids]), axis=1)
        for i, z in enumerate(ref["z"]):
            _source_check(z, source, ref, i)
    return ref


def _source_check(z, source, ref, i):
    _require(z.shape == (CAL+TEST, check_meter.SOURCES[source]) and z.dtype == np.float64
             and np.isfinite(z).all() and np.max(abs(z)) <= 10
             and np.max(abs(z.mean(1))) <= 1e-10
             and np.max(abs((z*z).mean(1)-1)) <= 1e-10, "Invalid source scores")
    # The published clean query control uses a float16 conversion. Validation does not.
    _require(np.array_equal(z[CAL:].astype("f2").argmax(1), ref["clean"][i])
             and np.array_equal(z[FIT:CAL].argmax(1), ref["teacher"][i]), "Source head mismatch")


def _capture(meter, source, i, ref, path):
    z, seed = ref["z"][i], SEEDS[i]
    meta = dict(source=source, rep=i, seed=seed, offset=OFFSET, direction="h2d",
                cache=ref["cache"], start_utc=timing.now(), before=timing.device(),
                cuda_runtime=meter.version)
    _require("RTX 4080 SUPER" in meta["before"]["name"] and meter.version//1000 == 13,
             "Unexpected GPU or runtime")
    meter.loop_check()
    levels = timing.standards(4096, seed+43)
    for warmup in levels[:4*timing.BATCH].reshape(4, timing.BATCH):
        meter.measure(timing.encode(warmup, timing.KIB), False)
    pre, wp = timing.transfers(meter, levels, False)
    us, wall = timing.transfers(meter, z, False)
    post, wo = timing.transfers(meter, levels, False)
    meter.loop_check()
    meta.update(end_utc=timing.now(), after=timing.device(), round_trip=True)
    with path.open("xb") as f:
        np.savez_compressed(f, z=z, ids=ref["ids"][i], cal_ids=ref["cal_ids"][i],
                            us=us, wall_ns=wall, pre=pre, pre_wall_ns=wp, post=post, post_wall_ns=wo)
    x, _, scale = timing.decode(pre, post, us, z, seed)
    scale.update(batch_wall_seconds=float(wall.sum()*1e-9),
                 payload_bytes=int(timing.encode(z, timing.KIB).sum()))
    meta.update(sha256=digest(path), outgoing_sha256=feature_digest(z),
                received_sha256=feature_digest(x), scale=scale)
    _write(path.with_suffix(".json"), meta)


def record(records=RECORDS, cache=CACHE):
    """Record all ten repetitions once. Do not select or replace individual runs."""
    records = Path(records)
    if records.exists() and any(records.iterdir()):
        raise FileExistsError("Use a fresh directory for a full acquisition")
    _require(cache is not None, "Feature cache required for recording")
    with threadpool_limits(limits=1):
        refs = {s: _reference(s, cache) for s in SOURCES}
    records.mkdir(parents=True, exist_ok=True)
    hashes = {}
    with timing.CudaMeter(3*1024**2, timing.BATCH) as meter:
        meter.loop_check()
        for source, i in ORDER:
            path = records / f"{source}_h2d_{i}.npz"
            _capture(meter, source, i, refs[source], path)
            log = path.with_suffix(".json")
            hashes[log.name] = digest(log)
            print("Recorded", path.name, flush=True)
    _write(records / "manifest.json", hashes)
    return verify(records)


def _index(records):
    """Validate acquisition order and the full roster before serving any split."""
    manifest = check_meter._read(records / "manifest.json")
    logs = [f"{s}_h2d_{i}.json" for s, i in ORDER]
    names = {"manifest.json", *logs, *(k.replace(".json", ".npz") for k in logs)}
    actual = {f.name for f in records.iterdir() if f.suffix in (".json", ".npz")}
    _require(list(manifest) == logs and actual == names, "Incomplete or reordered acquisition")
    sequence = {}
    previous = None
    for (s, i), name in zip(ORDER, logs, strict=True):
        check_meter._check_file(records/name, manifest[name])
        meta = check_meter._read(records/name)
        for key, value in dict(source=s, seed=SEEDS[i], direction="h2d", rep=i, offset=OFFSET).items():
            _equal(value, meta[key], name+"."+key)
        start, previous = check_meter._clock(meta, previous)
        sequence[s, i] = meta, (previous-start).total_seconds()
    return sequence


def _check_times(raw, elapsed):
    total = 0
    for k in ("pre", "us", "post"):
        a = raw[k]
        w = raw["wall_ns" if k == "us" else k+"_wall_ns"]
        shape = raw["z"].shape if k == "us" else (4096,)
        _require(a.shape == shape and a.dtype == np.float64 and np.isfinite(a).all() and a.min() >= 0
                 and np.array_equal(a, (a/1000).astype("f4").astype("f8")*1000), k+" event times")
        _require(w.shape == ((a.size+255)//256,) and w.dtype == np.int64 and w.min() > 0,
                 k+" batch times")
        total += sum(map(int, w))
    _require(total*1e-9 <= elapsed, "Batches exceed acquisition interval")


def _read(records, source, i, ref, index):
    meta, elapsed = index[source, i]
    path = records / f"{source}_h2d_{i}.npz"
    check_meter._check_file(path, meta["sha256"])
    _equal(ref["cache"], meta["cache"], "Feature digest")
    with np.load(path, allow_pickle=False) as file:
        _require(sorted(file.files) == sorted(check_meter.KEYS-{"labels"}), "Unexpected archive fields")
        raw = dict(file)
    for key in ("ids", "cal_ids"):
        _require(raw[key].dtype.kind in "iu" and np.array_equal(raw[key], ref[key][i]), key)
    z = raw["z"]
    _source_check(z, source, ref, i)
    if "z" in ref:
        _require(np.allclose(z, ref["z"][i], rtol=1e-10, atol=1e-10), "Feature cache scores")
    _check_times(raw, elapsed)
    x, quant = check_meter._decode(raw, SEEDS[i], meta["scale"])
    _equal(feature_digest(z), meta["outgoing_sha256"], "Outgoing scores SHA-256")
    _equal(feature_digest(x), meta["received_sha256"], "Decoded scores SHA-256")
    return dict(rep=i, seed=SEEDS[i], z=z, x=x, quant=quant, ids=raw["ids"],
                blocks=np.arange(TEST)//BLOCK, metadata=meta)


def runs(source, records=RECORDS, *, labels=True):
    """Yield the original five repeats. Pass labels=False to omit the scoring-only field."""
    records = Path(records)
    index = _index(records)
    ref = _reference(source, labels=labels)
    for i in range(5):
        row = _read(records, source, i, ref, index)
        if labels:
            row["labels"] = ref["labels"][i]
        yield row


def verify(records=RECORDS, cache=None):
    """Offline replay, optionally regenerating the outgoing source from the feature cache."""
    records = Path(records)
    index = _index(records)
    with threadpool_limits(limits=1):
        refs = {s: _reference(s, cache) for s in SOURCES}
        for source, i in ORDER:
            _read(records, source, i, refs[source], index)
    return dict(records=len(index), test_rows=len(index)*TEST, feature_cache_checked=cache is not None,
                manifest_sha256=digest(records / "manifest.json"))


def _pack(records, output):
    """Use fixed member order and timestamps for byte-reproducible packaging."""
    with ZipFile(output, "x") as archive:
        for path in sorted(records.iterdir()):
            if path.suffix in (".json", ".npz"):
                archive.writestr(ZipInfo(path.name), path.read_bytes())
    return digest(output)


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
    print(json.dumps(result, indent=2))
