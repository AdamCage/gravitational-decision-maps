"""Temporary synthetic source archives. Never access project labels or feature caches."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

from tests.test_drift_meter import _source
from utility_study import legacy as m


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


class LegacyInputs(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.root = root
        for sub in ("dev", "dev/predictions", "dev/results", "query", "features"):
            (root/sub).mkdir()
        self.enterContext(threadpool_limits(limits=1))
        self.enterContext(patch.multiple(m.old, ADAPTIVE=root/"dev", REFERENCE=root,
                                         CLASSES={"food": 5, "letters": 6, "external": 3}))
        self.enterContext(patch.multiple(m.retest, SECOND=root/"query/external.npz",
                                         CACHE=root/"features"))

    def _prior(self, source, z, ids):
        tag = source+"_multiple"
        f = m.old.ADAPTIVE/"predictions"/(tag+".npz")
        np.savez_compressed(f, ids=ids, **{"source/z": z})
        manifest = {"files": {tag: {"npz": _digest(f)}}}
        (m.old.ADAPTIVE/"decisions.json").write_text(json.dumps(manifest), encoding="utf-8")

    def _paired(self, source, start):
        _source(self.root, m.retest.CACHE, source, m.old.CLASSES[source])
        with np.load(m.retest.CACHE/(source+".npz"), allow_pickle=False) as data:
            blocks, cal, scores = m.inputs(data)
        order = np.random.default_rng(625007).permutation(len(scores))
        dev, ids = order[:5120].reshape(5, 1024), order[start:start+5120].reshape(5, 1024)
        z = np.concatenate((np.stack(cal), scores[dev]), axis=1)
        self._prior(source, z, dev)
        path = self.root/(source+".npz")
        y = (np.arange(len(scores)) % m.old.CLASSES[source]).astype("u1")
        np.savez_compressed(path, labels=y, blocks=blocks,
                            **{"clean/identity": np.tile(scores.astype("f2").argmax(1), (5, 1))})
        hashes = {"paired_study/results/"+p.name: _digest(p)
                  for p in (path, path.with_suffix(".json"))}
        (self.root/"release.json").write_text(json.dumps({"sha256": hashes}), encoding="utf-8")
        return dict(cal=z[:, :1280], dev=z[:, 1280:], dev_y=y[dev],
                    query=scores[ids], ids=ids, dev_ids=dev), y[ids]

    def _uci(self, duplicate=False):
        rng = np.random.default_rng(141)
        z = rng.normal(size=(5, 3328, 3))
        z = (z-z.mean(2, keepdims=True))/z.std(2, keepdims=True)
        dev, ids = rng.permutation(10240).reshape(2, 5, 1024)
        h = np.array([f"{i:064x}" for i in range(10240)], dtype="S64")
        if duplicate:
            h[ids[0, 0]] = h[dev[0, 0]]
        self._prior("external", z[:, :2304], dev)
        labels = m.old.ADAPTIVE/"results/external_labels.npz"
        np.savez_compressed(labels, ids=dev.ravel(), hashes=h[dev.ravel()], labels=dev.ravel()%3)
        second = m.retest.SECOND
        np.savez_compressed(second, ids=ids, hashes=h[ids],
                            z=np.concatenate((z[:, :1280], z[:, 2304:]), axis=1))
        self.enterContext(patch.object(m.retest, "SECOND_SHA256", _digest(second)))
        for folder, name, path in ((m.old.ADAPTIVE, "adaptive_study/results/external_labels.npz", labels),
                                   (second.parent, "drift_study/external.npz", second)):
            meta = {"files": {name: {"sha256": _digest(path)}}}
            (folder/"release.json").write_text(json.dumps(meta), encoding="utf-8")
        return dict(cal=z[:, :1280], dev=z[:, 1280:2304], dev_y=dev%3, query=z[:, 2304:],
                    ids=ids, dev_ids=dev), h[ids]

    def _check_build(self, source, expected):
        with patch.object(m.old, "test_targets", side_effect=AssertionError) as access:
            actual = m.build(source)
            self.assertEqual(set(actual), set(expected))
            for key, array in expected.items():
                np.testing.assert_array_equal(actual[key], array)
            ids = actual["ids"]
            self.assertEqual(np.intersect1d(ids, actual["dev_ids"]).size, 0)
            for bad in (actual["dev_ids"], ids[0], ids[::-1], ids[:, ::-1],
                        ids.ravel(), ids.astype(float), np.zeros_like(ids)):
                with self.assertRaises(ValueError):
                    m.test_targets(source, bad)
            access.assert_not_called()

    def test_feature_reconstruction_and_authorized_id_order(self):
        for source, start in (("food", 10880), ("letters", 5120)):
            expected, labels = self._paired(source, start)
            self._check_build(source, expected)
            np.testing.assert_array_equal(m.test_targets(source, expected["ids"]), labels)
            with (m.retest.CACHE/(source+".npz")).open("ab") as f:
                f.write(b"x")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                m.build(source)

    def test_development_only_with_invalid_sentinel_outside_subset(self):
        ids = np.random.default_rng(625007).permutation(18800)[:5120].reshape(5, 1024)
        labels = np.full(18800, 255, dtype="u1")
        labels[ids] = ids%6
        path = self.root/"labels.npz"
        np.savez_compressed(path, labels=labels)
        np.testing.assert_array_equal(m._dev_labels(path, _digest(path), "letters", ids), ids%6)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            m._dev_labels(path, "0"*64, "letters", ids)

    def test_external_segments_and_delayed_pixel_check(self):
        expected, hashes = self._uci()
        self._check_build("external", expected)
        ids = expected["ids"]
        with patch.object(m.old, "test_targets", return_value=ids%3) as check:
            np.testing.assert_array_equal(m.test_targets("external", ids), ids%3)
            source, rows, pixels = check.call_args.args
            self.assertEqual(source, "external")
            np.testing.assert_array_equal(rows, ids)
            np.testing.assert_array_equal(pixels, hashes)
        for path in (m.old.ADAPTIVE/"results/external_labels.npz", m.retest.SECOND):
            original = path.read_bytes()
            path.write_bytes(original+b"x")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                m.build("external")
            path.write_bytes(original)

    def test_reject_duplicate_pixels_and_unknown_task(self):
        self._uci(duplicate=True)
        with self.assertRaisesRegex(ValueError, "Repeated UCI"):
            m.build("external")
        with self.assertRaises(ValueError):
            m.build("k49")
