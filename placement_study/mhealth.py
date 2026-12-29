"""MHEALTH (Banos, Garcia & Saez, UCI 2014, CC BY 4.0).

Return aligned chest, left-ankle and right-arm accelerations in m/s².
See MHEALTH.md for provenance, label mapping and window boundaries.
"""
import argparse
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np


ROOT = Path(__file__).resolve().parents[1] / ".research" / "placement"
ARCHIVE = ROOT / "mhealth.zip"
CACHE = ROOT / "mhealth_windows.npz"
DOI = "https://doi.org/10.24432/C5TW22"
URL = "https://archive.ics.uci.edu/static/public/319/mhealth+dataset.zip"
SITES = ("chest", "ankle", "arm")
SUBJECTS = tuple(range(1, 11))
RATE, WINDOW = 50, 100
# Positions in each 24-column log, indexed from zero. Never load ECG,
# magnetometer or gyroscope columns into the signal matrix.
COLUMNS = (0, 1, 2, 5, 6, 7, 14, 15, 16, 23)
FIELDS = ("signals", "y", "subjects", "time")
ARCHIVE_BYTES = 75_567_983
ARCHIVE_SHA256 = "16ad0ce709f3f00df18f348610d15bce0884b79e2143f57f446493673f02b8e0"
DATA_SHA256 = "58fe4284f726e8973afaf56a18d0c8cdfb32c49c0c307c18a53d7b823116e71b"
# Original byte counts in the UCI inventory, in participant order 1..10.
LOG_BYTES = (30_019_680, 24_446_574, 22_788_438, 21_833_916, 22_285_024,
             18_243_582, 19_460_454, 24_087_426, 25_148_835, 18_500_501)
RAW_ROWS = (161280, 130561, 122112, 116736, 119808, 98304, 104448, 129024, 135168, 98304)
WINDOWS = (343, 348, 346, 346, 332, 315, 335, 326, 335, 329)


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _starts(activity):
    """Tile each maximal constant non-null run, starting at its own first row."""
    activity = np.asarray(activity)
    _check(activity.ndim == 1 and activity.size and activity.dtype.kind in "iuf"
           and np.isin(activity, np.arange(13)).all(), "Expected integer activities 0 through 12")
    boundary = np.r_[0, np.flatnonzero(activity[1:] != activity[:-1]) + 1, len(activity)]
    parts = [np.arange(a, b - WINDOW + 1, WINDOW, dtype=np.int64)
             for a, b in zip(boundary[:-1], boundary[1:], strict=True)
             if activity[a] > 0 and b - a >= WINDOW]
    return np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)


def _read_subject(stream, subject):
    _check(subject in SUBJECTS, "Unknown MHEALTH subject")
    rows = np.loadtxt(stream, usecols=COLUMNS, dtype=np.float64, ndmin=2, comments=None)
    _check(np.isfinite(rows).all(), "Nonfinite acceleration or activity")
    starts = _starts(rows[:, -1])
    index = starts[:, None] + np.arange(WINDOW)
    xyz = rows[index, :9].reshape(len(starts), WINDOW, 3, 3)
    result = dict(signals=xyz.transpose(2, 0, 1, 3).copy(),
                  y=rows[starts, -1].astype(np.int64) - 1,
                  subjects=np.full(len(starts), subject, dtype=np.int64), time=starts)
    return result, len(rows)


def _digest(batch):
    h = sha256()
    for k in FIELDS:
        data = np.ascontiguousarray(batch[k], dtype="<f8" if k == "signals" else "<i8")
        h.update(memoryview(data).cast("B"))
    return h.hexdigest()


def _build(archive):
    parts = []
    with ZipFile(archive) as source:
        paths = [f"MHEALTHDATASET/mHealth_subject{i}.log" for i in SUBJECTS]
        inventory = dict(zip(paths, LOG_BYTES, strict=True))
        inventory["MHEALTHDATASET/README.txt"] = 5197
        files = [info for info in source.infolist() if not info.is_dir()]
        _check(len(files) == len(inventory) and
               {f.filename: f.file_size for f in files} == inventory, "Unexpected UCI inventory")
        for i, member in zip(SUBJECTS, paths, strict=True):
            with source.open(member) as stream:
                data, rows = _read_subject(stream, i)
            _check(rows == RAW_ROWS[i - 1], "Unexpected MHEALTH log length")
            parts.append(data)
    return {k: np.concatenate([part[k] for part in parts], axis=1 if k == "signals" else 0)
            for k in FIELDS}


def _verify_archive(path):
    _check(path.stat().st_size == ARCHIVE_BYTES, "Wrong MHEALTH archive length")
    with path.open("rb") as stream:
        _check(file_digest(stream, "sha256").hexdigest() == ARCHIVE_SHA256,
               "Wrong MHEALTH archive SHA-256")


def _archive():
    if ARCHIVE.exists():
        _verify_archive(ARCHIVE)
        return ARCHIVE
    with NamedTemporaryFile(dir=ARCHIVE.parent, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        with urlopen(URL, timeout=180) as stream, path.open("wb") as target:
            while block := stream.read(1024 * 1024):
                _check(target.tell() + len(block) <= ARCHIVE_BYTES, "Oversized MHEALTH archive")
                target.write(block)
        _verify_archive(path)
        path.replace(ARCHIVE)
    finally:
        path.unlink(missing_ok=True)
    return ARCHIVE


def _validate(batch):
    _check(set(batch) == set(FIELDS), "Wrong MHEALTH fields")
    n = sum(WINDOWS)
    for k in FIELDS:
        shape = (len(SITES), n, WINDOW, 3) if k == "signals" else (n,)
        dtype = np.float64 if k == "signals" else np.int64
        _check(batch[k].shape == shape and batch[k].dtype == dtype, f"Invalid {k} array")
    _check(np.isfinite(batch["signals"]).all(), "Nonfinite acceleration")
    _check(np.array_equal(np.unique(batch["y"]), np.arange(12)), "Wrong activity codes")
    _check(np.array_equal(batch["subjects"], np.repeat(SUBJECTS, WINDOWS)),
           "Wrong participant order or window count")
    for i, rows in zip(SUBJECTS, RAW_ROWS, strict=True):
        t = batch["time"][batch["subjects"] == i]
        _check(t[0] >= 0 and t[-1] <= rows - WINDOW and (np.diff(t) >= WINDOW).all(),
               "Invalid or overlapping windows")
    _check(_digest(batch) == DATA_SHA256, "Wrong MHEALTH data SHA-256")


def load(*, rebuild=False):
    """Return signals[site, window, sample, xyz], y, subjects and raw start indices."""
    ROOT.mkdir(parents=True, exist_ok=True)
    if CACHE.exists() and not rebuild:
        with np.load(CACHE, allow_pickle=False) as cached:
            batch = {k: cached[k] for k in cached.files}
        _validate(batch)
        return batch
    batch = _build(_archive())
    _validate(batch)
    with NamedTemporaryFile(dir=CACHE.parent, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        with path.open("wb") as stream:
            np.savez(stream, **batch)
        path.replace(CACHE)
    finally:
        path.unlink(missing_ok=True)
    return batch


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true", help="Build windows from the verified ZIP")
    data = load(rebuild=parser.parse_args().rebuild)
    print("MHEALTH", DOI, "sites", SITES, "signals", data["signals"].shape)
    print("Verified arrays SHA-256", _digest(data))
