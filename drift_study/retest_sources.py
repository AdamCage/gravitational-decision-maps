"""Reproduce the 640-query retest split. Only test_targets reads test classes."""
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from threadpoolctl import threadpool_limits

from adaptive_study import external as uci
from paired_study.external import inputs
from . import sources as old
from .sources import _check, _read_verified


QUERY = 640
FOOD_START = 7680
CACHE = old.ROOT / ".research" / "paired" / "features"
SECOND = Path(__file__).with_name("external.npz")
SECOND_SHA256 = "e089ca2768287815c4fa8fbc23d6219c7a5a1547a05d16076aae3296eab9d310"


def _legacy_ids(source):
    perm = np.random.default_rng(625007).permutation(old.TEST_ROWS[source])
    if source == "food":
        return perm[FOOD_START:FOOD_START + old.REPS * QUERY].reshape(old.REPS, QUERY)
    _check(source == "letters", "Unknown legacy source")
    return perm[:old.REPS * old.QUERY].reshape(old.REPS, old.QUERY)[:, -QUERY:].copy()


def _same(actual, expected):
    _check(actual.shape == expected.shape and np.allclose(actual, expected, rtol=1e-10, atol=1e-10),
           "Changed classifier scores")


def _legacy(source, previous, first):
    ids = _legacy_ids(source)
    if source == "food":
        _check(not np.intersect1d(first, ids).size, "Food retest overlaps original queries")
    else:
        _check(np.array_equal(ids, first[:, -QUERY:]), "Wrong reused EMNIST rows")

    hashes = json.loads((old.REFERENCE / "release.json").read_text(encoding="utf-8"))["sha256"]
    key = f"paired_study/results/{source}"
    raw = (old.REFERENCE / (source + ".json")).read_bytes().replace(b"\r\n", b"\n")
    _check(sha256(raw).hexdigest() == hashes[key + ".json"], "Invalid source report SHA-256")
    info = json.loads(raw)
    _check(info["queries"] == old.TEST_ROWS[source], "Changed query count")
    # Pass a whitelist of decoded members to the source head. No y_test is available.
    keys = ("x_train", "x_test", "sha_train", "sha_test", "y_train")
    members = _read_verified(CACHE / (source + ".npz"), info["input_sha256"], *keys)
    with threadpool_limits(limits=1):
        blocks, calibration, query = inputs(dict(zip(keys, members, strict=True)))
    _check(len(query) == info["queries"], "Changed source test split")
    prior_blocks, predictions = _read_verified(
        old.REFERENCE / (source + ".npz"), hashes[key + ".npz"], "blocks", "clean/identity")
    _check(np.array_equal(blocks, prior_blocks), "Changed calibration allocation")
    _same(np.stack(calibration), previous[:, :old.CAL])
    _same(query[first], previous[:, old.CAL:])
    # The original published clean-control decisions include float16 transmission.
    _check(np.array_equal(query[ids].astype("f2").argmax(2),
                          predictions[np.arange(old.REPS)[:, None], ids]), "Wrong clean decisions")
    return dict(ids=ids, z=np.concatenate((previous[:, :old.CAL], query[ids]), axis=1))


def _split(path):
    with ZipFile(path) as archive:
        items = uci._members(archive, "Train")
        train, th = uci._read(archive, items)
        test, hashes = uci._read(archive, uci._members(archive, "Test"))
    n = old.REPS * old.QUERY
    head, blocks, order, _ = uci._split(th, hashes, shape=(old.REPS, old.CAL),
                                        queries=2*n + old.REPS*QUERY)
    _check(np.unique(order).size == order.size and np.unique(hashes[order]).size == order.size,
           "Repeated Devanagari image across test segments")
    return items, train, test, hashes, head, blocks, order


def _external(previous, first):
    second, ids2, hash2 = _read_verified(SECOND, SECOND_SHA256, "z", "ids", "hashes")
    old._scores("external", second)
    items, train, test, hashes, head, blocks, order = _split(old._verified_archive())
    n = first.size
    ids = order[2*n:].reshape(old.REPS, QUERY)
    _check(np.array_equal(order[:n], first.ravel())
           and np.array_equal(order[n:2*n].reshape(first.shape), ids2)
           and np.array_equal(hashes[ids2], hash2), "Changed previous Devanagari test allocation")
    y = uci._targets(items, head, uci._classes(items))
    with threadpool_limits(limits=1):
        fit = uci._fit(train, head, y)
        cal = uci._score(train, blocks.ravel(), fit).reshape(old.REPS, old.CAL, -1)
        for z, indices in ((previous, first), (second, ids2)):
            _same(cal, z[:, :old.CAL])
            _same(uci._score(test, indices.ravel(), fit).reshape(old.REPS, old.QUERY, -1),
                  z[:, old.CAL:])
        query = uci._score(test, ids.ravel(), fit).reshape(old.REPS, QUERY, -1)
    return dict(z=np.concatenate((previous[:, :old.CAL], query), axis=1),
                ids=ids, hashes=hashes[ids])


def build(source):
    """Return registered scores, IDs, and for Devanagari the S64 pixel hashes."""
    _check(source in old.CLASSES, "Unknown source")
    previous, first = old._previous(source)
    result = (_external(previous, first) if source == "external"
              else _legacy(source, previous, first))
    z = result["z"]
    _check(z.shape == (old.REPS, old.CAL + QUERY, old.CLASSES[source])
           and z.dtype == np.float64 and np.isfinite(z).all()
           and np.max(abs(z.mean(2))) <= 1e-10 and np.max(abs((z*z).mean(2)-1)) <= 1e-10,
           "Invalid standardized scores")
    return result


@lru_cache(maxsize=1)
def _third_ids(path, digest):
    """Retain only the third ID segment for the verified archive."""
    return _split(path)[-1][2*old.REPS*old.QUERY:].copy()


def test_targets(source, ids, hashes=None):
    """Decode only after fixing predictions. IDs must follow registered order."""
    ids = old._ids(source, ids)
    if source == "external":
        archive = old._verified_archive()
        expected = _third_ids(archive, uci.ARCHIVE_SHA256)
    else:
        expected = _legacy_ids(source).ravel()
    _check(np.array_equal(ids.ravel(), expected[np.isin(expected, ids)]),
           "Unexpected retest IDs or order")
    if source != "external":
        return old.test_targets(source, ids)
    hashes = np.asarray(hashes)
    _check(hashes.shape == ids.shape and hashes.dtype == np.dtype("S64"),
           "Expected matching Devanagari pixel hashes")
    with ZipFile(archive) as data:
        items = uci._members(data, "Test")
        _, actual = uci._read(data, [items[i] for i in ids.ravel()])
        _check(np.array_equal(actual, hashes.ravel()), "Changed Devanagari pixel hashes")
        names = uci._classes(uci._members(data, "Train"))
        return uci._targets(items, ids.ravel(), names).reshape(ids.shape)
