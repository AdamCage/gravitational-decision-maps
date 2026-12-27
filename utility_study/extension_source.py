"""Extend the pinned Kuzushiji-49 snapshot to Test positions [5120, 35840).

See K49.md for attribution, transformations and CC BY-SA 4.0. The earlier
evaluation decoded the Test label array, scoring its first subset only.
This module's build() never loads that file.
"""
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from . import k49
from .k49 import _check


FIRST = Path(__file__).with_name("inputs") / "k49.npz"
FIRST_SHA256 = "a542936280063479f78030acaec54807b5cfaaa26a2dada9c2cc447abdb72379"
REPS = 30


def _same(archive, **arrays):
    """Require exact reproduction, including dtype, shape and all score bits."""
    for key, a in arrays.items():
        old = archive[key]
        _check(old.shape == a.shape and old.dtype == a.dtype and old.tobytes() == a.tobytes(),
               f"Changed original K49 array: {key}")


def _allocation(train, test):
    raw = FIRST.read_bytes()
    _check(sha256(raw).hexdigest() == FIRST_SHA256, "Original K49 input SHA-256 mismatch")
    with np.load(BytesIO(raw), allow_pickle=False) as data:
        archive = dict(data)
    _check(set(archive) == {"cal", "dev", "dev_y", "query", "ids", "hashes", "cal_ids", "dev_ids"},
           "Unexpected original K49 arrays")

    th, h = k49._hashes(train), k49._hashes(test)
    cal, dev, head, first = k49._split(th, h)
    _same(archive, cal_ids=cal, dev_ids=dev, ids=first, hashes=h[first])

    # Keep every singleton in its original row order, then reproduce the
    # permutation of the entire eligible Test set, including the first slice.
    _, inverse, counts = np.unique(h, return_inverse=True, return_counts=True)
    eligible = np.flatnonzero((counts[inverse] == 1) & ~np.isin(h, th))
    stop = first.size + REPS*k49.QUERY
    _check(eligible.size >= stop, "Insufficient unique Test images for extension")
    order = np.random.default_rng(k49.TEST_SEED).permutation(eligible)[:stop]
    _check(np.array_equal(order[:first.size], first.ravel()), "Changed first Test permutation")
    _check(np.unique(order).size == np.unique(h[order]).size == stop
           and not np.isin(h[order], th).any(), "Pixel overlap across K49 splits")
    ids = order[first.size:].reshape(REPS, k49.QUERY).copy()
    return archive, cal, dev, head, first, ids, h[ids]


def build():
    """Refit one historical head, verify all eight archived arrays, score the extension."""
    train, test = k49._load("train-imgs"), k49._load("test-imgs")
    archive, cal, dev, head, first, ids, hashes = _allocation(train, test)
    labels = k49._load("train-labels")
    with threadpool_limits(limits=1):
        fit = k49._fit(train, head, labels[head])
        _same(archive, cal=k49._score(train, cal, fit), dev=k49._score(train, dev, fit),
              dev_y=labels[dev].astype(np.uint8), query=k49._score(test, first, fit))
        query = k49._score(test, ids, fit)
    _check(query.shape == (*ids.shape, k49.CLASSES) and query.dtype == np.float64
           and np.isfinite(query).all() and np.max(np.abs(query.mean(2))) <= 1e-10
           and np.max(np.abs((query**2).mean(2)-1)) <= 1e-10, "Invalid extended scores")
    return dict(ids=ids, hashes=hashes, query=query)


def test_targets(ids, hashes):
    """Open Test labels only after checking every registered ID and pixel hash."""
    ids, hashes = np.asarray(ids), np.asarray(hashes)
    _check(ids.shape == (REPS, k49.QUERY) and ids.dtype.kind in "iu"
           and hashes.shape == ids.shape and hashes.dtype == np.dtype("S64"),
           "Expected complete extension IDs and S64 hashes")
    expected, pixels = _allocation(k49._load("train-imgs"), k49._load("test-imgs"))[-2:]
    _check(np.array_equal(ids, expected) and np.array_equal(hashes, pixels),
           "Changed extension order or pixel hashes")
    return k49._load("test-labels")[expected].astype(np.uint8)
