"""Read the released physical-study splits. No model fitting, downloads or device calls.

Run python -m adaptive_study.measurements to build/check the local input cache.
Cache files contain only z and x. Every read verifies the published hashes.
Fit on [:FIT], choose on [FIT:CAL] using val, evaluate on [CAL:] using test.
The same image IDs recur across conditions. Do not pool these as new samples.
"""
import argparse
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from physical_study import audit, check_meter, check_radio, pluto, radio, radio_data
from physical_study.common import CAL, N_FIT as FIT, ROOT, SEEDS, feature_digest


BASE = ROOT / "physical_study"
RECORDS = ROOT / ".research/physical/meter"
CACHE = ROOT / ".research/adaptive/measured"
GPU_TAGS = tuple(f"{s}_{d}" for s in check_meter.SOURCES for d in check_meter.DIRECTIONS)
_RADIO = {check_radio._tag(b, k, m): (b, k, m)
          for b, settings in check_radio.SETTINGS.items() for k in settings for m in radio.MODES}
RADIO_TAGS = tuple(_RADIO)
TAGS = GPU_TAGS + RADIO_TAGS


def _published(tag):
    folder = BASE / ("duration_results" if tag in GPU_TAGS else "radio_results")
    path = folder / (tag + ".json")
    hashes = check_meter._read(BASE / "release.json")["files"]
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    key = path.relative_to(ROOT).as_posix()
    if sha256(raw).hexdigest() != hashes[key]["sha256"]:
        raise ValueError(f"{tag}: report SHA-256 mismatch")
    report = json.loads(raw, object_pairs_hook=audit._object)
    path = path.with_suffix(".npz")
    digest = hashes[path.relative_to(ROOT).as_posix()]["sha256"]
    if digest != report["decisions_sha256"]:
        raise ValueError(f"{tag}: unregistered decision archive")
    check_meter._check_file(path, digest)
    with np.load(path, allow_pickle=False) as archive:
        data = {k: archive[k] for k in archive.files if k != "source/z"}
    return report, data


@lru_cache(maxsize=30)
def _trace(name, bits):
    return check_radio._trace(name, bits, ROOT / radio_data.CACHE, ROOT / pluto.DEFAULT_DIR)


def _decode(tag, rep, run, records):
    if tag in GPU_TAGS:
        path = Path(records) / f"{tag}_{rep}.npz"
        check_meter._check_file(path, run["record"]["sha256"])
        with np.load(path, allow_pickle=False) as raw:
            x, _ = check_meter._decode(raw, SEEDS[rep], run["scale"])
            return raw["z"], x
    bits, setting, mode = _RADIO[tag]
    anchor = "arof_7_matched" if bits == 4 else "pluto_15_matched"
    with np.load(BASE / "radio_results" / (anchor + ".npz"), allow_pickle=False) as data:
        z = data["source/z"][rep]
    names = radio_data.ELIGIBLE[rep*5:rep*5+5] if bits == 4 else (setting,)
    sources = []
    for name in names:
        c = _trace(name, bits)
        rx = getattr(c, f"rx{setting}") if bits == 4 else c.rx
        sources.append((c.tx, rx, None))
    x, _, _ = radio.replay(z, sources, bits, mode, rep)
    return z, x


def _pair(tag, rep, run, shape, cache, records):
    path = Path(cache) / f"{tag}_{rep}.npz" if cache is not None else None
    cached = path is not None and path.exists()
    if cached:
        with np.load(path, allow_pickle=False) as data:
            z, x = data["z"], data["x"]
    else:
        z, x = _decode(tag, rep, run, records)
    for a, key in ((z, "outgoing_sha256"), (x, "received_sha256")):
        if a.shape != shape or a.dtype != np.float64 or feature_digest(a) != run[key]:
            raise ValueError(f"{tag} run {rep}: invalid input or {key} mismatch")
        a.flags.writeable = False
    if path is not None and not cached:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            np.savez(tmp, z=z, x=x)
        Path(tmp.name).replace(path)
    return z, x


def runs(tag, cache=CACHE, *, records=RECORDS):
    """Yield the original repeats in order. cache=None bypasses the disk cache.

    z and x include calibration and test rows. ids, labels, blocks and test are
    evaluation-only. val includes teacher and identity, whose test key is raw.
    methods retains the original config, bytes, validation hits and tie order.
    direct is the repeated-label alternative for ordered radio, else None.
    """
    if tag not in TAGS:
        raise ValueError(f"Unknown physical condition: {tag}")
    report, data = _published(tag)
    shape = CAL + data["ids"].shape[1], check_meter.SOURCES[report["source"]]
    for a in data.values():
        a.flags.writeable = False
    for i, run in enumerate(report["runs"]):
        z, x = _pair(tag, i, run, shape, cache, records)
        test = {k[5:]: v[i] for k, v in data.items() if k.startswith("test/")}
        val = {k[4:]: v[i] for k, v in data.items() if k.startswith("val/")}
        yield dict(tag=tag, source=report["source"], rep=i, seed=SEEDS[i], z=z, x=x,
                   ids=data["ids"][i], labels=data["labels"][i], blocks=data["blocks"][i],
                   test=test, val=val, selected=run["selected"], methods=run["methods"],
                   direct=data["alternative/sent"][i] if "alternative/sent" in data else None)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, default=CACHE)
    cli.add_argument("--records", type=Path, default=RECORDS)
    args = cli.parse_args()
    for condition in TAGS:
        count = sum(1 for _ in runs(condition, args.cache, records=args.records))
        print(condition, count, "verified", flush=True)
