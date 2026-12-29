"""Two-second aligned windows from the continuous REALDISP copy. See REALDISP.md."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np


ROOT = Path(__file__).resolve().parents[1] / ".research" / "shared_history" / "realdisp"
CACHE = ROOT / "windows_2s.npz"
DOI = "https://doi.org/10.24432/C5GP6D"
UCI = "https://archive.ics.uci.edu/static/public/305/realdisp+activity+recognition+dataset.zip"
UCI_SHA256 = "41a8f5ee472058f8a469de53e8307e21ae92eda7604a1b04b3fc085a59ba5530"
REVISION = "5c2c067a80d886c960fc03ae178e10fc0913a157"
MIRROR = f"https://huggingface.co/datasets/imics-lab-txst/realdisp/resolve/{REVISION}/"
MANIFEST = (65455, "799dcf8f70cbbb83765b68075face8e09b62832b576e20ed43d698a9ee90d619")
CARD = (11920, "82073c9ee2d4cea992f41361519247c068a52a734f93e2705b99895a0df3eaf7")
# SHA-256 from the LFS inventory at REVISION for all 17 continuous tables.
FILES = {
    1: (153741475, "25e8d9f738ef0d51380355a86c2be70f9cc940d6924f6c4177fc4b0b12af99d2"),
    2: (382562863, "418f85200eefd1b5ace1593018b3e2b6cc56bdf39763567696ba7bde6373c304"),
    3: (118579144, "cf26e77dade8a55dfe108d96e8eebbec13f5bb0f832b4ad19445595367b6d8c2"),
    4: (127143079, "db01844b2967a3d5de1d5e89496d8e51f6b0bede628fd9a7a467522d1075f0d8"),
    5: (394010149, "6e7cfb5690ba6ac6747ee8120a6ccc7ce2309c44a76a4816042d960e1829f7fc"),
    6: (51357906, "d589a434a222cc494ce4fe0d1ccfe29f601c2ef5997d8e27098104f7b232f147"),
    7: (117386345, "2bc1622f9e41bd050caf0babd707e5466d20b89518cd116c0be841d3e8d9588f"),
    8: (159959739, "7e904a4c27a5031d6a7fa239ff48c3ae15c1a181ffba1dd0d43ceede62cabd92"),
    9: (171680160, "d8c3b78f62c5a879f87be7ec54c06000ebea10fbfb25d6901359b54b1522dbc2"),
    10: (173754165, "0940e971866c0308abf1b77c7a910fe06ea58d2ee95e8865abbceb775c7af17d"),
    11: (133521966, "f27285198cb832e41592fbc64f82667287887bc4285c15e64f7ab54678635233"),
    12: (129762301, "9fd8e5efde296507df9397a528d6ba018b6cf4be62d0ba038d1822c38ea2986c"),
    13: (95594806, "c2dad3946370a547283b61a3b8d3f97a3c580a4d34b1ffa5a01983e77a0ada83"),
    14: (172830224, "74a05bde8ccce29b67812982622c1bd4b33a0031a20b43b640084d30af89a43f"),
    15: (344755842, "607a99fc897733dd888dfa093edf64286fcd97c0a55a520806c8688973db89e6"),
    16: (119944336, "3353f4f87561df54b165c7d811696847a9f3cbcd0e1603249a8c7abf6efa6402"),
    17: (117534778, "91cde17832ee1189926ff5bc28a0a108462df60ac44b2e6b7b367de54ee6d5ef"),
}
SITES = ("back", "right_lower_arm", "right_calf")
COLUMNS = tuple(f"{site}_acc_{axis}" for site in SITES for axis in "xyz")
SESSIONS = ("ideal", "self")
RATE, WINDOW, MIN_WINDOWS = 50, 100, 129
SUBJECTS = (1, 2, 3, 4, 5, 8, 9, 10, 11, 12)
COUNTS = ((442, 438, 382, 333, 448, 401, 455, 455, 495, 493),
          (481, 474, 446, 435, 454, 404, 458, 448, 413, 390))
FIELDS = ("signals", "y", "subjects", "time", "session", "recording")
DATA_SHA256 = "180c0cad4e504a0ce374ade6233cd9738b8b5e80f5532e2d74557480f750c60b"


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _file(key, spec):
    size, digest = spec
    path = ROOT / Path(key).name

    def verify(candidate):
        _check(candidate.stat().st_size == size, f"Unexpected size of {key}")
        with candidate.open("rb") as f:
            _check(file_digest(f, "sha256").hexdigest() == digest, f"Wrong SHA-256 for {key}")

    if path.exists():
        verify(path)
        return path
    with NamedTemporaryFile(dir=ROOT, delete=False) as tmp:
        part = Path(tmp.name)
    try:
        with urlopen(MIRROR + key, timeout=180) as stream, part.open("wb") as target:
            while block := stream.read(1024 * 1024):
                _check(target.tell() + len(block) <= size, f"Oversized file {key}")
                target.write(block)
        verify(part)
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)
    return path


def _sources():
    metadata = json.loads(_file("manifest.json", MANIFEST).read_bytes())
    card = _file("README.md", CARD).read_text(encoding="utf-8")
    _check(metadata["source_url"] == UCI and metadata["source_sha256"] == UCI_SHA256
           and "license: cc-by-4.0" in card and DOI in card, "Source or license mismatch")
    _check(metadata["streams"]["body"]["rate"] == RATE and len(set(metadata["activities"])) == 33,
           "Unexpected rate or activity set")
    tables = {int(row["person"]): row for row in metadata["files"]}
    _check(len(metadata["files"]) == len(tables) and set(tables) == set(FILES)
           and sum(row["rows"] for row in tables.values()) == 6_969_875, "Unexpected file list")

    def get(i):
        row = tables[i]
        key = f"continuous/sub-{i}__body.parquet"
        _check(row["file"] == key and row["stream"] == "body"
               and set(COLUMNS) <= set(row["channels"]), "Bad stream or accelerometer layout")
        return _file(key, FILES[i])

    with ThreadPoolExecutor(max_workers=4) as executor:
        paths = dict(zip(FILES, executor.map(get, FILES), strict=True))
    return metadata["activities"], tables, paths


def _starts(labels):
    """Tile constant, non-null actions within exactly one continuous recording."""
    a = np.asarray(labels)
    _check(a.ndim == 1 and a.dtype.kind in "iu" and np.isin(a, np.arange(34)).all(),
           "Invalid activity sequence")
    cuts = np.r_[0, np.flatnonzero(a[1:] != a[:-1]) + 1, len(a)]
    parts = [np.arange(i, j - WINDOW + 1, WINDOW, dtype=np.int64)
             for i, j in zip(cuts[:-1], cuts[1:], strict=True)
             if j - i >= WINDOW and a[i] != 0]
    return np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)


def _concat(parts):
    return {k: np.concatenate([p[k] for p in parts], axis=1 if k == "signals" else 0)
            for k in FIELDS}


def _session(person, mode, rec, time_s, names, acc, activities):
    """Recover log-relative sample offsets, retaining clock restarts as hard boundaries."""
    offset, pieces = 0, []
    lookup = {name: i for i, name in enumerate(activities, 1)}
    lookup[None] = 0
    prefix = f"subject{person}_{SESSIONS[mode]}_"
    cuts = np.r_[0, np.flatnonzero(rec[1:] != rec[:-1]) + 1, len(rec)]
    for i, j in zip(cuts[:-1], cuts[1:], strict=True):
        if not rec[i].startswith(prefix):
            continue
        segment = len(pieces) + 1
        _check(rec[i] == prefix + str(segment), "Unexpected recording order")
        t = time_s[i:j]
        _check(np.allclose(t, np.arange(len(t)) / RATE, atol=1e-8, rtol=0),
               "Unexpected sampling clock")
        labels = np.fromiter((lookup.get(label, -1) for label in names[i:j]), dtype=np.int64)
        starts = _starts(labels)
        index = i + starts[:, None] + np.arange(WINDOW)
        xyz = acc[index].reshape(len(starts), WINDOW, 3, 3)
        _check(np.isfinite(xyz).all(), "Nonfinite acceleration")
        pieces.append(dict(signals=xyz.transpose(2, 0, 1, 3).astype(np.float64),
                           y=labels[starts] - 1, subjects=np.full_like(starts, person),
                           time=offset + starts, session=np.full_like(starts, mode),
                           recording=np.full_like(starts, segment)))
        offset += j - i
    return _concat(pieces) if pieces else None


def _read(person, path, info, activities):
    import pyarrow.parquet as pq

    data = pq.ParquetFile(path).read(columns=["time_s", "recording", *COLUMNS, "activity"])
    rec = data["recording"].to_numpy()
    _check(len(rec) == info["rows"] and len(set(rec)) == info["recordings"],
           "Unexpected number of samples or recordings")
    clock = data["time_s"].to_numpy()
    names = data["activity"].to_numpy()
    acc = np.column_stack([data[k].to_numpy() for k in COLUMNS])
    _check(acc.dtype == np.float32, "Unexpected source precision")
    return [_session(person, mode, rec, clock, names, acc, activities) for mode in range(2)]


def _build():
    try:
        import pyarrow.parquet  # noqa: F401
    except ImportError as error:
        raise ImportError("Rebuilding requires PyArrow. See shared_history/REALDISP.md") from error
    activities, tables, paths = _sources()
    chosen, parts = [], []
    for person in sorted(paths):
        pair = _read(person, paths[person], tables[person], activities)
        if all(s is not None and len(s["time"]) >= MIN_WINDOWS for s in pair):
            chosen.append(person)
            parts.extend(pair)
        if len(chosen) == 10:
            break
    _check(tuple(chosen) == SUBJECTS, "Unexpected eligible participants")
    return _concat(parts)


def _digest(batch):
    h = sha256()
    for k in FIELDS:
        data = np.ascontiguousarray(batch[k], dtype="<f8" if k == "signals" else "<i8")
        h.update(memoryview(data).cast("B"))
    return h.hexdigest()


def _validate(batch):
    _check(set(batch) == set(FIELDS), "Unexpected REALDISP fields")
    n = sum(map(sum, COUNTS))
    for k in FIELDS:
        shape = (3, n, WINDOW, 3) if k == "signals" else (n,)
        dtype = np.float64 if k == "signals" else np.int64
        _check(batch[k].shape == shape and batch[k].dtype == dtype, f"Bad array {k}")
    _check(np.isfinite(batch["signals"]).all(), "Nonfinite acceleration")
    _check(np.isin(batch["y"], np.arange(33)).all(), "Invalid activity")
    start = 0
    for pos, person in enumerate(SUBJECTS):
        for mode, counts in enumerate(COUNTS):
            part = slice(start, start + counts[pos])
            _check((batch["subjects"][part] == person).all() and
                   (batch["session"][part] == mode).all(), "Unexpected session or person")
            t = batch["time"][part]
            r = batch["recording"][part]
            _check(t[0] >= 0 and (np.diff(t) >= WINDOW).all() and
                   r[0] >= 1 and (np.diff(r) >= 0).all(), "Overlapping or disordered windows")
            start = part.stop
    _check(_digest(batch) == DATA_SHA256, "Wrong REALDISP data SHA-256")


def load(*, rebuild=False):
    """Return [site,window,sample,axis] accelerations and aligned integer metadata."""
    ROOT.mkdir(parents=True, exist_ok=True)
    if CACHE.exists() and not rebuild:
        with np.load(CACHE, allow_pickle=False) as stored:
            data = dict(stored)
        _validate(data)
        return data
    data = _build()
    _validate(data)
    with NamedTemporaryFile(dir=ROOT, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        with path.open("wb") as stream:
            np.savez(stream, **data)
        path.replace(CACHE)
    finally:
        path.unlink(missing_ok=True)
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--rebuild", action="store_true", help="Verify and parse continuous Parquet files")
    result = load(rebuild=cli.parse_args().rebuild)
    print("REALDISP", SITES, result["signals"].shape, _digest(result))
    print("Subjects", SUBJECTS)
    for i, session in enumerate(SESSIONS):
        print(session, COUNTS[i], sum(COUNTS[i]))
