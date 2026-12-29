"""UCI Daily and Sports Activities (Barshan & Altun, 2010, CC BY 4.0).

Return synchronous torso, right arm and right leg accelerations in m/s².
'Time' is the within-person archive index. Never feed it into a classifier:
its quotient by 60 equals the activity ID. See DSADS.md for provenance.
"""
import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np


ROOT = Path(__file__).resolve().parents[1] / ".research" / "placement"
ARCHIVE = ROOT / "dsads.zip"
CACHE = ROOT / "dsads_windows.npz"
DOI = "https://doi.org/10.24432/C5C59F"
URL = "https://archive.ics.uci.edu/static/public/256/daily+and+sports+activities.zip"
ARCHIVE_SHA256 = "f42ad7744ecf14151c9fa3a86dfb5b24de9d7cb7ffe956ef5de242983459c77e"
REVISION = "a6bc9b9bd946bca98a006c05c129a09c2a8770cc"
MIRROR = f"https://huggingface.co/datasets/imics-lab-txst/dsads/resolve/{REVISION}/"
FILES = {
    "manifest.json": (15790, "c834a1ca626f5d588b37b640ee99e1cc30de74d42ee0f5711e5168bb08c0a890"),
    "windows/windows.json": (1109, "b9ebd3073ff87e5e751c10da110222d7449f1482e8c6694de44d92d4b001d73d"),
    "windows/windows.npz": (121088681, "513284ed475efcb3b61fba42d51c483c22993b28d62a28b23aecde87a268c687"),
}
DATA_SHA256 = "20de2c84e4cda4b641f98f7cd9f7886c4590d485f537f2980e0729417a0279ef"
SITES = ("torso", "right_arm", "right_leg")
SUBJECTS = tuple(range(1, 9))
RATE, WINDOW = 25, 125
ACTIVITIES, SEGMENTS = 19, 60
COLUMNS = (0, 1, 2, 9, 10, 11, 27, 28, 29)
MIRROR_COLUMNS = (0, 1, 2, 6, 7, 8, 18, 19, 20)
FIELDS = ("signals", "y", "subjects", "time")


def _layout():
    """Subject-major order with 19 sessions per subject, each split into 60 files."""
    per_person = ACTIVITIES * SEGMENTS
    subjects = np.repeat(np.array(SUBJECTS, dtype=np.int64), per_person)
    time = np.tile(np.arange(per_person, dtype=np.int64), len(SUBJECTS))
    return dict(y=time // SEGMENTS, subjects=subjects, time=time)


def _paths(layout):
    return [f"data/a{t // SEGMENTS + 1:02d}/p{p}/s{t % SEGMENTS + 1:02d}.txt"
            for p, t in zip(layout["subjects"], layout["time"], strict=True)]


def _window(stream):
    """Preserve xyz order and row alignment across devices. No gravity removal."""
    rows = np.loadtxt(stream, delimiter=",", comments=None, dtype=np.float64,
                      usecols=COLUMNS, ndmin=2)
    if rows.shape != (WINDOW, len(COLUMNS)) or not np.isfinite(rows).all():
        raise ValueError("Invalid DSADS accelerometer window")
    # Match the published window copy's single rounding even on a UCI replay.
    return rows.astype(np.float32).astype(np.float64).reshape(WINDOW, 3, 3).transpose(1, 0, 2)


def _build(archive):
    layout = _layout()
    paths = _paths(layout)
    with ZipFile(archive) as source:
        entries = [info.filename for info in source.infolist() if not info.is_dir()]
        if sorted(entries) != sorted(paths):
            raise ValueError("Missing, duplicate or unexpected DSADS segments")
        signals = np.empty((len(SITES), len(paths), WINDOW, 3), dtype=np.float64)
        for i, name in enumerate(paths):
            with source.open(name) as stream:
                signals[:, i] = _window(stream)
    return dict(signals=signals, **layout)


def _digest(batch):
    h = sha256()
    for field in FIELDS:
        data = np.ascontiguousarray(batch[field], dtype="<f8" if field == "signals" else "<i8")
        h.update(memoryview(data).cast("B"))
    return h.hexdigest()


def _file(url, path, digest, size=None):
    """Verify before parsing. Do not silently replace a corrupted local copy."""
    def verify(candidate):
        if size is not None and candidate.stat().st_size != size:
            raise ValueError(f"Wrong length for {path.name}")
        with candidate.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Wrong SHA-256 for {path.name}")

    if path.exists():
        verify(path)
        return path
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        part = Path(tmp.name)
    try:
        with urlopen(url, timeout=180) as source, part.open("wb") as target:
            while block := source.read(1024 * 256):
                if target.tell() + len(block) > (size or 180_000_000):
                    raise ValueError(f"Oversized download for {path.name}")
                target.write(block)
        verify(part)
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)
    return path


def _mirror_file(key):
    size, digest = FILES[key]
    return _file(MIRROR + key, ROOT / ("dsads-hf-" + Path(key).name), digest, size)


def _metadata():
    manifest = json.loads(_mirror_file("manifest.json").read_bytes())
    meta = json.loads(_mirror_file("windows/windows.json").read_bytes())
    expected = [f"unit{unit}_acc_{axis}" for unit in (1, 2, 4) for axis in "xyz"]
    if (manifest["source_sha256"] != ARCHIVE_SHA256 or manifest["source_url"] != URL or
            meta["rate_hz"] != RATE or meta["length"] != WINDOW or
            meta["seconds"] != WINDOW / RATE or len(meta["classes"]) != ACTIVITIES or
            meta["files"]["windows.npz"]["windows"] != ACTIVITIES * SEGMENTS * len(SUBJECTS) or
            [meta["channels"][i] for i in MIRROR_COLUMNS] != expected):
        raise ValueError("Unexpected DSADS source, channels or segmentation")


def _from_windows(path):
    """Reorder archive axes (activity, subject, segment) into subject-major order."""
    layout = _layout()
    n = len(layout["time"])
    order = np.arange(n).reshape(ACTIVITIES, len(SUBJECTS), SEGMENTS).transpose(1, 0, 2).ravel()
    with np.load(path, allow_pickle=False) as data:
        x = data["X"]
        if x.shape != (n, 30, WINDOW) or x.dtype != np.float32:
            raise ValueError("Invalid DSADS input windows")
        if (not np.array_equal(data["y"][order], layout["y"]) or
                not np.array_equal(data["person"][order], layout["subjects"])):
            raise ValueError("Unexpected DSADS participant or activity order")
        selected = x[order[:, None], MIRROR_COLUMNS, :]
    signals = selected.reshape(n, 3, 3, WINDOW).transpose(1, 0, 3, 2)
    return dict(signals=np.ascontiguousarray(signals, dtype=np.float64), **layout)


def _validate(batch):
    if set(batch) != set(FIELDS):
        raise ValueError("Unexpected DSADS fields")
    layout = _layout()
    for field, expected in layout.items():
        if batch[field].dtype != np.int64 or not np.array_equal(batch[field], expected):
            raise ValueError(f"Invalid DSADS {field}")
    a = batch["signals"]
    if (a.shape != (len(SITES), len(layout["time"]), WINDOW, 3) or
            a.dtype != np.float64 or not np.isfinite(a).all()):
        raise ValueError("Invalid DSADS signals")
    if _digest(batch) != DATA_SHA256:
        raise ValueError("DSADS array SHA-256 mismatch")


def load(*, rebuild=False, uci=False):
    """Return signals[site, window, sample, xyz], y, subjects and archive indices."""
    ROOT.mkdir(parents=True, exist_ok=True)
    if CACHE.exists() and not (rebuild or uci):
        with np.load(CACHE, allow_pickle=False) as cached:
            batch = {k: cached[k] for k in cached.files}
        _validate(batch)
        return batch
    if uci:
        batch = _build(_file(URL, ARCHIVE, ARCHIVE_SHA256))
    else:
        _metadata()
        batch = _from_windows(_mirror_file("windows/windows.npz"))
    _validate(batch)
    with NamedTemporaryFile(dir=CACHE.parent, delete=False) as tmp:
        part = Path(tmp.name)
    try:
        with part.open("wb") as stream:
            np.savez(stream, **batch)
        part.replace(CACHE)
    finally:
        part.unlink(missing_ok=True)
    return batch


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=["prepare"], nargs="?", default="prepare")
    cli.add_argument("--rebuild", action="store_true", help="Rebuild from the pinned window files")
    cli.add_argument("--uci", action="store_true", help="Rebuild from the original UCI ZIP")
    args = cli.parse_args()
    result = load(rebuild=args.rebuild, uci=args.uci)
    print("DSADS", DOI, "sites", SITES, "signals", result["signals"].shape)
    print("Verified arrays SHA-256", _digest(result))
