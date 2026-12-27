"""Build label-blind evaluation vectors for UCI Devanagari, dataset 389.

Call inputs() before prediction. Call labels(batch) only after all predictions
have been committed. No evaluation labels are stored in the score cache.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile
from zlib import decompress

import numpy as np
from threadpoolctl import threadpool_limits

from paired_study.profiles import standardize

DEFAULT_DIR = Path(".research/adaptive/external")
URL = "https://archive.ics.uci.edu/static/public/389/devanagari+handwritten+character+dataset.zip"
ARCHIVE_BYTES = 80417803
ARCHIVE_SHA256 = "752e6a2e6b0d1b475375e6a9db937918bbbf7c6b7d137dbe234264029fd3b88d"
CLASSES = 46
CALIBRATION = (5, 1280)
QUERY = 5120
TRAIN_SEED = 891143
TEST_SEED = 891149
RIDGE = .01
FEATURES = 640
PREFIX = "DevanagariHandwrittenCharacterDataset/"


@dataclass(frozen=True)
class Batch:
    calibration: np.ndarray
    test: np.ndarray
    blocks: np.ndarray
    test_ids: np.ndarray
    test_hashes: np.ndarray
    meta: dict
    archive: Path


def _check(condition, reason):
    if not condition:
        raise ValueError(reason)


def _digest(path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def download(directory=DEFAULT_DIR):
    """Fetch one pinned source archive without extracting any member paths."""
    directory = Path(directory)
    path = directory / "devanagari.zip"
    if not path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        with urlopen(URL, timeout=180) as response:
            data = response.read(ARCHIVE_BYTES + 1)
        _check(len(data) == ARCHIVE_BYTES and sha256(data).hexdigest() == ARCHIVE_SHA256,
               "Unexpected UCI archive")
        with NamedTemporaryFile(dir=directory, delete=False) as handle:
            handle.write(data)
        Path(handle.name).replace(path)
    _check(_digest(path) == ARCHIVE_SHA256, "Cached UCI archive has changed")
    return path


def _pixels(png):
    # All 92,000 pinned PNGs use grayscale 8-bit, one IDAT and the Sub filter.
    # This intentionally narrow decoder rejects other files. The archive digest
    # and member CRCs have already been checked before any image reaches it.
    _check(png[:33] == bytes.fromhex("89504e470d0a1a0a0000000d494844520000002000000020080000000056112528")
           and png[37:41] == b"IDAT" and len(png) == int.from_bytes(png[33:37], "big") + 57
           and png[-12:] == bytes.fromhex("0000000049454e44ae426082"), "Unexpected PNG layout")
    rows = np.frombuffer(decompress(png[41:-16]), dtype=np.uint8).reshape(32, 33)
    _check(np.all(rows[:, 0] == 1), "Unexpected PNG filter")
    return rows[:, 1:].cumsum(axis=1, dtype=np.uint8)


def _members(source, split):
    # Preserve central-directory order. Only partition names enter sampling.
    return [item for item in source.infolist()
            if item.filename.startswith(PREFIX + split + "/") and item.filename.endswith(".png")]


def _classes(items):
    def order(name):
        kind, index, *_ = name.split("_")
        return int(index) - 1 if kind == "character" else 36 + int(index)

    names = sorted({item.filename.split("/")[-2] for item in items}, key=order)
    _check([order(name) for name in names] == list(range(CLASSES)), "Unexpected training vocabulary")
    return names


def _targets(items, selected, names):
    indices = {name: i for i, name in enumerate(names)}
    return np.array([indices[items[i].filename.split("/")[-2]] for i in selected], dtype=np.uint8)


def _read(source, items):
    images = np.empty((len(items), 32, 32), dtype=np.uint8)
    hashes = np.empty(len(items), dtype="S64")
    for i, item in enumerate(items):
        images[i] = _pixels(source.read(item))
        hashes[i] = sha256(images[i]).hexdigest()
    return images, hashes


def _split(train_hashes, test_hashes, shape=CALIBRATION, queries=QUERY):
    """Drop all within-side repeats and any test image present anywhere in train."""
    def singles(hashes):
        _, at, count = np.unique(hashes, return_index=True, return_counts=True)
        return np.sort(at[count == 1])

    train = singles(train_hashes)
    test = singles(test_hashes)
    test = test[~np.isin(test_hashes[test], train_hashes)]
    count = int(np.prod(shape))
    _check(len(train) > count and len(test) >= queries, "Not enough disjoint images")
    order = np.random.default_rng(TRAIN_SEED).permutation(train)
    target = np.random.default_rng(TEST_SEED).permutation(test)[:queries]
    info = dict(removed_train=len(train_hashes)-len(train), removed_test=len(test_hashes)-len(test),
                eligible_test=len(test), head_rows=len(train)-count)
    return order[count:], order[:count].reshape(shape), target, info


def _features(images):
    """Unsigned 9-bin orientation histograms plus average intensity on an 8x8 grid."""
    x = images.astype(np.float32) / 255.
    gradients_y, gradients_x = np.gradient(x, axis=(1, 2))
    angle = np.arctan2(gradients_y, gradients_x) * (9 / np.pi)
    # Interpolate angular votes across the 0/180-degree wrap.
    low = np.floor(angle)
    weight = angle - low
    low = low.astype(np.int32) % 9
    mag = np.hypot(gradients_x, gradients_y)
    cell = np.arange(32, dtype=np.int32) // 4
    offset = 9*(64*np.arange(len(x), dtype=np.int32)[:, None, None] + cell[:, None]*8 + cell)
    size = len(x)*64*9
    hist = np.bincount((offset+low).ravel(), (mag*(1-weight)).ravel(), minlength=size)
    hist += np.bincount((offset+(low+1) % 9).ravel(), (mag*weight).ravel(), minlength=size)
    hist = hist.reshape(len(x), 64, 9)
    root = np.sqrt(hist / (hist.sum(axis=2, keepdims=True) + .01))
    mean = x.reshape(len(x), 8, 4, 8, 4).mean(axis=(2, 4))
    return np.column_stack((root.reshape(len(x), 576), mean.reshape(len(x), 64)))


def _chunks(indices):
    for start in range(0, len(indices), 1024):
        yield indices[start:start+1024]


def _fit(images, head, train_y):
    """Fit a centered ridge head using sufficient statistics of head rows alone."""
    _check(len(head) == len(train_y) and np.array_equal(np.unique(train_y), np.arange(CLASSES)),
           "Missing training class")
    gram = np.zeros((FEATURES, FEATURES))
    cross = np.zeros((FEATURES, CLASSES))
    total = np.zeros(FEATURES)
    n = len(head)
    for idx in _chunks(np.arange(n)):
        x = _features(images[head[idx]])
        gram += x.T @ x
        cross += x.T @ np.eye(CLASSES)[train_y[idx]]
        total += x.sum(0)
    mean = total / n
    center = np.bincount(train_y, minlength=CLASSES) / n
    cov = gram/n - np.outer(mean, mean)
    scale = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    matrix = cov / np.outer(scale, scale) + RIDGE*np.eye(FEATURES)
    rhs = (cross/n - np.outer(mean, center)) / scale[:, None]
    coeff = np.linalg.solve(matrix, rhs) / scale[:, None]
    return mean, center, coeff


def _score(images, ids, fit):
    mean, center, coeff = fit
    return np.vstack([standardize((_features(images[idx])-mean) @ coeff + center)
                      for idx in _chunks(ids)])


def _build(path):
    with ZipFile(path) as source:
        a, b = _members(source, "Train"), _members(source, "Test")
        _check((len(a), len(b)) == (78200, 13800), "Unexpected UCI split")
        train, train_hashes = _read(source, a)
        test, test_hashes = _read(source, b)
        head, blocks, ids, sizes = _split(train_hashes, test_hashes)
        names = _classes(a)
        y = _targets(a, head, names)
    with threadpool_limits(limits=1):
        fit = _fit(train, head, y)
        calibration = _score(train, blocks.ravel(), fit).reshape(*CALIBRATION, CLASSES)
        query = _score(test, ids, fit)
    meta = dict(source="UCI Devanagari Handwritten Character Dataset", doi="10.24432/C5XS53",
                archive_sha256=ARCHIVE_SHA256, class_names=names, train_seed=TRAIN_SEED,
                test_seed=TEST_SEED, head_sha256=sha256(train_hashes[head]).hexdigest(),
                calibration_sha256=sha256(train_hashes[blocks]).hexdigest(),
                test_sha256=sha256(test_hashes[ids]).hexdigest(),
                original_train=len(a), original_test=len(b), calibration_shape=list(CALIBRATION),
                test_rows=len(ids), features=FEATURES, ridge=RIDGE, **sizes)
    return Batch(calibration, query, blocks, ids, test_hashes[ids], meta, path)


def _fingerprint(batch):
    digest = sha256(json.dumps(batch.meta, sort_keys=True).encode("utf-8"))
    for array in (batch.calibration, batch.test, batch.blocks, batch.test_ids, batch.test_hashes):
        digest.update(np.ascontiguousarray(array))
    return digest.hexdigest()


def inputs(directory=DEFAULT_DIR):
    """Return scores and row IDs, never test targets. Cache is keyed by source code."""
    path = download(directory)
    version = sha256((Path(__file__).read_bytes() + np.__version__.encode()
                      + Path(standardize.__code__.co_filename).read_bytes())).hexdigest()
    cache = path.with_name("scores_" + version[:16] + ".npz")
    if not cache.exists():
        data = _build(path)
        with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            np.savez(handle, calibration=data.calibration, test=data.test, blocks=data.blocks,
                     test_ids=data.test_ids, test_hashes=data.test_hashes, meta=json.dumps(data.meta),
                     digest=_fingerprint(data))
        Path(handle.name).replace(cache)
    with np.load(cache, allow_pickle=False) as z:
        data = Batch(z["calibration"], z["test"], z["blocks"], z["test_ids"], z["test_hashes"],
                     json.loads(str(z["meta"])), path)
        _check(_fingerprint(data) == str(z["digest"]), "Score cache has changed")
    _check(data.meta["archive_sha256"] == ARCHIVE_SHA256 and data.test.shape == (QUERY, CLASSES)
           and data.calibration.shape == CALIBRATION + (CLASSES,), "Unexpected external score cache")
    return data


def labels(batch):
    """Decode test targets only at evaluation, checking exact image IDs and order."""
    _check(_digest(batch.archive) == ARCHIVE_SHA256, "Changed UCI archive")
    with ZipFile(batch.archive) as source:
        items = _members(source, "Test")
        names = _classes(_members(source, "Train"))
        _check(names == batch.meta["class_names"] and batch.test_ids.shape == (QUERY,)
               and np.all((0 <= batch.test_ids) & (batch.test_ids < len(items)))
               and len(np.unique(batch.test_ids)) == QUERY, "Changed class map or row IDs")
        _, selected = _read(source, [items[i] for i in batch.test_ids])
        _check(np.array_equal(selected, batch.test_hashes)
               and sha256(selected).hexdigest() == batch.meta["test_sha256"], "Changed test order")
        return _targets(items, batch.test_ids, names)


if __name__ == "__main__":
    batch = inputs()
    print(json.dumps(batch.meta, indent=2))
    print("Score cache fingerprint", _fingerprint(batch))
