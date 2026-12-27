"""Reproduce the registered sources without decoding any test targets in build()."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from threadpoolctl import threadpool_limits

from adaptive_study import external as uci


ROOT = Path(__file__).resolve().parents[1]
ADAPTIVE = ROOT / "adaptive_study"
REFERENCE = ROOT / "paired_study" / "results"
ARCHIVE = ROOT / uci.DEFAULT_DIR / "devanagari.zip"
CLASSES = {"food": 101, "letters": 47, "external": 46}
TEST_ROWS = {"food": 25248, "letters": 18800, "external": 13800}
REPS, CAL, QUERY = 5, 1280, 1024


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _read_verified(path, expected, *keys):
    """Verify bytes before decoding only the requested members."""
    with path.open("rb") as stream:
        _check(hashlib.file_digest(stream, "sha256").hexdigest() == expected,
               f"{path.name} SHA-256 mismatch")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as data:
            _check(len(set(data.files)) == len(data.files), "Repeated NPZ member")
            return tuple(data[key] for key in keys)


def _ids(source, ids):
    ids = np.asarray(ids)
    _check(source in CLASSES and ids.ndim and ids.size and ids.dtype.kind in "iu"
           and ids.min() >= 0 and int(ids.max()) < TEST_ROWS[source]
           and np.unique(ids).size == ids.size, "Invalid source or test IDs")
    return ids.astype(np.int64, copy=False)


def _scores(source, z):
    _check(z.shape == (REPS, CAL + QUERY, CLASSES[source]) and z.dtype == np.float64
           and np.isfinite(z).all() and np.max(abs(z.mean(2))) <= 1e-10
           and np.max(abs((z*z).mean(2) - 1)) <= 1e-10, "Invalid standardized scores")


def _previous(source):
    tag = source + "_multiple"
    manifest = json.loads((ADAPTIVE / "decisions.json").read_text(encoding="utf-8"))
    path = ADAPTIVE / "predictions" / (tag + ".npz")
    z, ids = _read_verified(path, manifest["files"][tag]["npz"], "source/z", "ids")
    _scores(source, z)
    ids = _ids(source, ids)
    _check(ids.shape == (REPS, QUERY), "Wrong test split shape")
    if source != "external":
        order = np.random.default_rng(625007).permutation(TEST_ROWS[source])
        _check(np.array_equal(ids.ravel(), order[:ids.size]), "Changed original query order")
    return z, ids


def _verified_archive():
    _check(ARCHIVE.stat().st_size == uci.ARCHIVE_BYTES and uci._digest(ARCHIVE) == uci.ARCHIVE_SHA256,
           "Changed UCI archive")
    return ARCHIVE


def _split(archive):
    """Only pixel content and the original split determine sampling and order."""
    with ZipFile(archive) as source:
        a = uci._members(source, "Train")
        b = uci._members(source, "Test")
        train, train_hashes = uci._read(source, a)
        test, test_hashes = uci._read(source, b)
    head, blocks, order, _ = uci._split(train_hashes, test_hashes,
                                         shape=(REPS, CAL), queries=2 * REPS * QUERY)
    return a, train, test, test_hashes, head, blocks, order


def build(source):
    """Return scores and IDs for prediction. The UCI branch adds S64 pixel hashes."""
    _check(source in CLASSES, "Unknown source")
    z, ids = _previous(source)
    if source != "external":
        return dict(z=z, ids=ids)

    items, train, test, hashes, head, blocks, order = _split(_verified_archive())
    old, new = np.split(order, 2)
    _check(np.array_equal(old, ids.ravel()) and not np.intersect1d(old, new).size,
           "Wrong UCI split or overlap with the original test")
    # Training labels are used for the ridge head only. No test class names
    # or pixel labels enter permutation, fitting, comparison or output.
    y = uci._targets(items, head, uci._classes(items))
    with threadpool_limits(limits=1):
        fit = uci._fit(train, head, y)
        calibration = uci._score(train, blocks.ravel(), fit).reshape(REPS, CAL, -1)
        previous = uci._score(test, old, fit).reshape(REPS, QUERY, -1)
        _check(np.allclose(calibration, z[:, :CAL], rtol=1e-10, atol=1e-10)
               and np.allclose(previous, z[:, CAL:], rtol=1e-10, atol=1e-10),
               "Rebuilt UCI head differs from previously committed scores")
        # Preserve the committed calibration bit pattern on every platform.
        z[:, CAL:] = uci._score(test, new, fit).reshape(REPS, QUERY, -1)
    _scores(source, z)
    ids = new.reshape(REPS, QUERY)
    return dict(z=z, ids=ids, hashes=hashes[ids])


@lru_cache(maxsize=1)
def _second_ids(archive, sha256):
    """Cache only the ID allocation, keyed by the already verified archive."""
    order = _split(archive)[-1]
    return order[REPS * QUERY:].copy()


def test_targets(source, ids, hashes=None):
    """Decode only after freezing decisions. Preserve the supplied ID shape."""
    ids = _ids(source, ids)
    if source != "external":
        manifest = json.loads((REFERENCE / "release.json").read_text(encoding="utf-8"))
        path = REFERENCE / (source + ".npz")
        expected = manifest["sha256"]["paired_study/results/" + path.name]
        labels, = _read_verified(path, expected, "labels")
        _check(labels.shape == (TEST_ROWS[source],) and labels.dtype == np.uint8
               and int(labels.max()) < CLASSES[source], "Invalid reference targets")
        return labels[ids]

    hashes = np.asarray(hashes)
    _check(hashes.shape == ids.shape and hashes.dtype == np.dtype("S64"),
           "Expected an aligned matrix of UCI pixel hashes")
    archive = _verified_archive()
    expected = _second_ids(archive, uci.ARCHIVE_SHA256)
    _check(np.isin(ids, expected).all() and
           (ids.size != expected.size or np.array_equal(ids.ravel(), expected)),
           "Unexpected UCI test IDs or order")
    with ZipFile(archive) as data:
        items = uci._members(data, "Test")
        _, actual = uci._read(data, [items[i] for i in ids.ravel()])
        _check(np.array_equal(hashes.ravel(), actual), "Changed UCI test pixel hashes")
        names = uci._classes(uci._members(data, "Train"))
        return uci._targets(items, ids.ravel(), names).reshape(ids.shape)
