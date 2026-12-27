"""Labelled historical windows and disjoint unlabelled queries for three simulations.

See LEGACY.md for splits and source manifests. Only test_targets() may return
evaluation classes, after the complete decisions have been fixed.
"""
from hashlib import file_digest, sha256
import json
from zipfile import ZipFile

import numpy as np
from threadpoolctl import threadpool_limits

from drift_study import retest_sources as retest, sources as old
from drift_study.sources import _check, _read_verified
from paired_study.external import inputs


START = {"food": 10880, "letters": 5120}


def _query_ids(source):
    order = np.random.default_rng(625007).permutation(old.TEST_ROWS[source])
    start = START[source]
    return order[start:start+old.REPS*old.QUERY].reshape(old.REPS, old.QUERY)


def _dev_labels(path, expected, source, ids):
    """Select only historical uint8 records from the shared compressed label member."""
    with path.open("rb") as stream:
        _check(file_digest(stream, "sha256").hexdigest() == expected, "Source archive SHA-256")
        stream.seek(0)
        with ZipFile(stream) as archive, archive.open("labels.npy") as labels:
            _check(np.lib.format.read_magic(labels) == (1, 0), "Unknown labels format")
            shape, _, dtype = np.lib.format.read_array_header_1_0(labels)
            _check(shape == (old.TEST_ROWS[source],) and dtype == np.uint8, "Unexpected label layout")
            start = labels.tell()
            result = np.empty(ids.size, dtype=np.uint8)
            # Monotone seeks allow DEFLATE to skip intervening bytes in one pass.
            rows = ids.ravel()
            for j in np.argsort(rows):
                labels.seek(start + int(rows[j]))
                result[j] = labels.read(1)[0]
    return result.reshape(ids.shape)


def _paired(source, previous, dev_ids):
    ids = _query_ids(source)
    _check(not np.intersect1d(ids, dev_ids).size, "Query overlaps development")
    hashes = json.loads((old.REFERENCE / "release.json").read_text(encoding="utf-8"))["sha256"]
    key = f"paired_study/results/{source}"
    raw = (old.REFERENCE / (source + ".json")).read_bytes().replace(b"\r\n", b"\n")
    _check(sha256(raw).hexdigest() == hashes[key + ".json"], "Invalid source report SHA-256")
    info = json.loads(raw)
    _check(info["queries"] == old.TEST_ROWS[source], "Changed query count")
    keys = ("x_train", "x_test", "sha_train", "sha_test", "y_train")
    members = _read_verified(retest.CACHE / (source + ".npz"), info["input_sha256"], *keys)
    with threadpool_limits(limits=1):
        blocks, calibration, all_scores = inputs(dict(zip(keys, members, strict=True)))
    _check(len(all_scores) == info["queries"], "Changed source test split")
    path = old.REFERENCE / (source + ".npz")
    digest = hashes[key + ".npz"]
    prior, predictions = _read_verified(path, digest, "blocks", "clean/identity")
    _check(np.array_equal(blocks, prior), "Changed calibration allocation")
    retest._same(np.stack(calibration), previous[:, :old.CAL])
    retest._same(all_scores[dev_ids], previous[:, old.CAL:])
    query = all_scores[ids]
    _check(np.array_equal(query.astype("f2").argmax(2), predictions[np.arange(old.REPS)[:, None], ids]),
           "Wrong clean decisions")
    return ids, query, _dev_labels(path, digest, source, dev_ids)


def _released(base, path):
    manifest = json.loads((base / "release.json").read_text(encoding="utf-8"))
    return manifest["files"][path]["sha256"]


def _second():
    path = retest.SECOND
    digest = _released(path.parent, "drift_study/external.npz")
    _check(digest == retest.SECOND_SHA256, "Changed UCI segment digest")
    z, ids, hashes = _read_verified(path, digest, "z", "ids", "hashes")
    old._scores("external", z)
    ids = old._ids("external", ids)
    _check(ids.shape == (old.REPS, old.QUERY) and hashes.shape == ids.shape
           and hashes.dtype == np.dtype("S64"), "Wrong UCI query layout")
    return z, ids, hashes


def _external(previous, dev_ids):
    second, ids, hashes = _second()
    _check(np.array_equal(second[:, :old.CAL], previous[:, :old.CAL]), "Changed UCI calibration")
    _check(not np.intersect1d(ids, dev_ids).size, "UCI query overlaps development")
    path = old.ADAPTIVE / "results" / "external_labels.npz"
    digest = _released(old.ADAPTIVE, "adaptive_study/results/external_labels.npz")
    rows, dev_hashes, labels = _read_verified(path, digest, "ids", "hashes", "labels")
    _check(rows.dtype.kind in "iu" and np.array_equal(rows, dev_ids.ravel())
           and dev_hashes.shape == labels.shape == rows.shape
           and dev_hashes.dtype == hashes.dtype, "Invalid UCI development order")
    _check(np.unique(np.concatenate((dev_hashes, hashes.ravel()))).size == 2*ids.size,
           "Repeated UCI image content")
    return ids, second[:, old.CAL:], labels.reshape(dev_ids.shape)


def build(source):
    """Build six arrays. Development targets come from the earlier query segment only."""
    _check(source in old.CLASSES, "Unknown source")
    previous, dev_ids = old._previous(source)
    ids, query, labels = (_external(previous, dev_ids) if source == "external"
                          else _paired(source, previous, dev_ids))
    cal, dev = previous[:, :old.CAL], previous[:, old.CAL:]
    old._scores(source, np.concatenate((cal, query), axis=1))
    _check(labels.shape == dev_ids.shape and labels.dtype.kind in "iu" and labels.min() >= 0
           and int(labels.max()) < old.CLASSES[source], "Invalid development classes")
    return dict(cal=cal, dev=dev, dev_y=labels, query=query, ids=ids, dev_ids=dev_ids)


def test_targets(source, ids):
    """Reject partial, permuted and historical IDs before accessing query targets."""
    ids = old._ids(source, ids)
    _check(ids.shape == (old.REPS, old.QUERY), "Expected all five query blocks")
    if source == "external":
        _, expected, hashes = _second()
    else:
        expected, hashes = _query_ids(source), None
    _check(np.array_equal(ids, expected), "Unexpected query IDs or order")
    return old.test_targets(source, ids, hashes)
