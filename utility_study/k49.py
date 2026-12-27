"""Kuzushiji-49 on the pinned anokas/kuzushiji version 3 snapshot.

See K49.md for attribution, CC BY-SA 4.0, transformations and version limits.
build() never opens test labels. Only test_targets() may decode them, after
the entire query order and its pixel hashes have been checked.
"""
import argparse
from hashlib import file_digest, sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from threadpoolctl import threadpool_limits

from adaptive_study.external import _features, _chunks, FEATURES, RIDGE
from paired_study.profiles import standardize


ROOT = Path(__file__).resolve().parents[1] / ".research" / "utility" / "k49"
URL = "https://www.kaggle.com/api/v1/datasets/download/anokas/kuzushiji/"
FILES = {
    "train-imgs": (65894671, "b8a23c40adc70ee31c0907f41e5cc0e4349dd1fac9d667e961c3b2761ce37065"),
    "train-labels": (164485, "fbfef4750ce9aa70b6072f0bca7daa9e80e2d79b379d5ae923265a63396260e4"),
    "test-imgs": (10931372, "f29af82046b9930608bc9047942cc0a41332c1523ba5b863ab9f9992b5f87e5d"),
    "test-labels": (27450, "299be30ea32c2cc69318f5a5a579ffbffb0a6a1ccff134fb0ca834cd525ad6af"),
}
TRAIN, TEST, CLASSES = 232365, 38547, 49
REPS, CAL, DEV, QUERY, HEAD = 5, 1280, 1024, 1024, 60000
TRAIN_SEED, TEST_SEED = 1034129, 1034151


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _verified(stream, key):
    size, expected = FILES[key]
    _check(stream.seek(0, 2) == size, f"Unexpected {key} byte count")
    stream.seek(0)
    _check(file_digest(stream, "sha256").hexdigest() == expected, f"{key} SHA-256 mismatch")
    stream.seek(0)


def fetch():
    """Fetch individual public files if absent. Verify bytes without decoding arrays."""
    ROOT.mkdir(exist_ok=True, parents=True)
    for key, (size, expected) in FILES.items():
        path = ROOT / f"k49-{key}.npz"
        if not path.exists():
            with urlopen(URL + path.name + "?datasetVersionNumber=3", timeout=180) as response:
                body = response.read(size + 1_000_000)
            # Some Kaggle responses wrap the single requested NPZ inside a ZIP.
            if sha256(body).hexdigest() != expected:
                with ZipFile(BytesIO(body)) as archive:
                    _check(archive.namelist() == [path.name]
                           and archive.getinfo(path.name).file_size == size, "Unexpected Kaggle ZIP")
                    body = archive.read(path.name)
            _check(len(body) == size and sha256(body).hexdigest() == expected, "Unexpected NPZ")
            with path.open("xb") as stream:
                stream.write(body)
        with path.open("rb") as stream:
            _verified(stream, key)


def _load(key):
    n = TRAIN if key.startswith("train-") else TEST
    with (ROOT / f"k49-{key}.npz").open("rb") as stream:
        _verified(stream, key)
        with np.load(stream, allow_pickle=False) as data:
            _check(data.files == ["arr_0"], f"Unexpected {key} array names")
            a = data["arr_0"]
    if key.endswith("imgs"):
        _check(a.shape == (n, 28, 28) and a.dtype == np.uint8, f"Invalid {key} images")
    else:
        _check(a.shape == (n,) and a.dtype.kind in "iu" and a.min() >= 0
               and int(a.max()) < CLASSES, f"Invalid {key} indices")
    return a


def _hashes(images):
    return np.array([sha256(image.tobytes()).hexdigest() for image in images], dtype="S64")


def _split(train_hashes, test_hashes):
    """Keep singletons within each split. Exclude all train matches from test."""
    def unique_rows(hashes):
        _, idx, counts = np.unique(hashes, return_index=True, return_counts=True)
        return np.sort(idx[counts == 1])
    train = unique_rows(train_hashes)
    test = unique_rows(test_hashes)
    test = test[~np.isin(test_hashes[test], train_hashes)]
    start = REPS * CAL
    stop = start + REPS * DEV
    _check(len(train) >= stop + HEAD and len(test) >= REPS * QUERY, "Insufficient unique images")
    order = np.random.default_rng(TRAIN_SEED).permutation(train)
    ids = np.random.default_rng(TEST_SEED).permutation(test)[:REPS * QUERY]
    return (order[:start].reshape(REPS, CAL), order[start:stop].reshape(REPS, DEV),
            order[stop:stop + HEAD], ids.reshape(REPS, QUERY))


def _features28(images):
    return _features(np.pad(images, ((0, 0), (2, 2), (2, 2))))


def _fit(images, rows, labels):
    """Centered ridge fit on training-head rows only, using sufficient statistics."""
    _check(np.array_equal(np.unique(labels), np.arange(CLASSES)), "Missing head class")
    n = len(rows)
    total = np.zeros(FEATURES)
    gram = np.zeros((FEATURES, FEATURES))
    cross = np.zeros((FEATURES, CLASSES))
    for idx in _chunks(np.arange(n)):
        x = _features28(images[rows[idx]])
        total += x.sum(0)
        gram += x.T @ x
        cross += x.T @ np.eye(CLASSES)[labels[idx]]
    mean = total / n
    center = np.bincount(labels, minlength=CLASSES) / n
    cov = gram/n - np.outer(mean, mean)
    scale = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    lhs = cov / np.outer(scale, scale) + RIDGE * np.eye(FEATURES)
    rhs = (cross/n - np.outer(mean, center)) / scale[:, None]
    return mean, center, np.linalg.solve(lhs, rhs) / scale[:, None]


def _score(images, ids, fit):
    mean, center, weights = fit
    scores = [standardize((_features28(images[idx]) - mean) @ weights + center)
              for idx in _chunks(ids.ravel())]
    return np.vstack(scores).reshape(*ids.shape, CLASSES)


def build():
    """Return standardized source scores, original IDs and Train-only dev labels."""
    train = _load("train-imgs")
    test = _load("test-imgs")
    hashes = _hashes(test)
    cal, dev, head, ids = _split(_hashes(train), hashes)
    labels = _load("train-labels")
    with threadpool_limits(limits=1):
        fit = _fit(train, head, labels[head])
        return dict(cal=_score(train, cal, fit), dev=_score(train, dev, fit),
                    dev_y=labels[dev].astype(np.uint8), query=_score(test, ids, fit),
                    ids=ids, hashes=hashes[ids], dev_ids=dev, cal_ids=cal)


def test_targets(ids, hashes):
    """Require the complete registered query array before opening the label file."""
    ids, hashes = np.asarray(ids), np.asarray(hashes)
    _check(ids.shape == (REPS, QUERY) and ids.dtype.kind in "iu"
           and hashes.shape == ids.shape and hashes.dtype == np.dtype("S64"),
           "Expected complete query IDs and S64 hashes")
    train_hashes = _hashes(_load("train-imgs"))
    test_hashes = _hashes(_load("test-imgs"))
    expected = _split(train_hashes, test_hashes)[-1]
    _check(np.array_equal(ids, expected) and np.array_equal(hashes, test_hashes[expected]),
           "Changed query order or pixel hashes")
    return _load("test-labels")[expected].astype(np.uint8)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("fetch",))
    cli.parse_args()
    fetch()
    print("Verified four Kuzushiji-49 files without decoding targets.")
