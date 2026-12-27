"""Temporary synthetic archives only. No published data or real targets."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from adaptive_study import external as uci
from drift_study import retest_sources as rt, sources as old
from tests.test_adaptive_external import _png


class RetestSources(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.root = root
        self.rng = np.random.default_rng(94562)
        (root / "predictions").mkdir()
        (root / "cache").mkdir()
        self.enterContext(patch.multiple(
            old, ARCHIVE=root / "devanagari.zip", ADAPTIVE=root, REFERENCE=root,
            CLASSES=dict(food=4, letters=4, external=3),
            TEST_ROWS=dict(food=530, letters=530, external=21), QUERY=16))
        self.enterContext(patch.multiple(rt, CACHE=root / "cache", SECOND=root / "second.npz",
                                         FOOD_START=100, QUERY=8))
        self.addCleanup(rt._third_ids.cache_clear)

    def _prior(self, source, z, ids):
        tag = source + "_multiple"
        file = self.root / "predictions" / (tag + ".npz")
        np.savez(file, ids=ids, **{"source/z": z})
        manifest = {"files": {tag: {"npz": uci._digest(file)}}}
        (self.root / "decisions.json").write_text(json.dumps(manifest), encoding="utf-8")

    def _legacy(self, source):
        n, m = 6500, 530
        data = dict(x_train=self.rng.normal(size=(n, 6)), x_test=self.rng.normal(size=(m, 6)),
                    sha_train=np.arange(n), sha_test=n+np.arange(m), y_train=np.arange(n) % 4)
        cache = rt.CACHE / (source + ".npz")
        # Deliberately omit y_test from the feature cache.
        np.savez(cache, **data)
        blocks, cal, query = rt.inputs(data)
        order = np.random.default_rng(625007).permutation(m)
        first = order[:80].reshape(5, 16)
        self._prior(source, np.concatenate((np.stack(cal), query[first]), axis=1), first)
        info = self.root / (source + ".json")
        info.write_bytes(json.dumps(dict(input_sha256=uci._digest(cache), queries=m)).encode())
        labels = (np.arange(m) % 4).astype(np.uint8)
        path = self.root / (source + ".npz")
        np.savez(path, labels=labels, blocks=blocks,
                 **{"clean/identity": np.tile(query.astype("f2").argmax(1), (5, 1))})
        sums = {"paired_study/results/" + f.name: uci._digest(f) for f in (path, info)}
        (self.root / "release.json").write_text(json.dumps(dict(sha256=sums)), encoding="utf-8")
        selected = order[100:140].reshape(5, 8) if source == "food" else first[:, 8:]
        return selected, query[selected], labels[selected]

    def _uci(self):
        self.enterContext(patch.multiple(old, REPS=2, CAL=2, QUERY=3))
        self.enterContext(patch.object(rt, "QUERY", 2))
        train = self.rng.integers(256, size=(32, 32, 32), dtype=np.uint8)
        test = self.rng.integers(256, size=(21, 32, 32), dtype=np.uint8)
        test[0] = train[0]
        test[1] = test[2]
        with ZipFile(old.ARCHIVE, "w") as data:
            for name, images in (("Train", train), ("Test", test)):
                for i, image in enumerate(images):
                    data.writestr(f"{uci.PREFIX}{name}/character_{i%3+1}_mock/{i}.png", _png(image))
        self.enterContext(patch.multiple(
            uci, CLASSES=3, FEATURES=8, _features=lambda x: x.reshape(len(x), -1)[:, :8].astype(float),
            ARCHIVE_SHA256=uci._digest(old.ARCHIVE), ARCHIVE_BYTES=old.ARCHIVE.stat().st_size))
        order = np.random.default_rng(891143).permutation(len(train))
        head = order[4:]
        fit = uci._fit(train, head, head % 3)
        cal = uci._score(train, order[:4], fit).reshape(2, 2, 3)
        eligible = np.random.default_rng(891149).permutation(np.arange(3, 21))
        def segment(idx):
            ids = idx.reshape(2, -1)
            q = uci._score(test, idx, fit).reshape(2, -1, 3)
            h = np.array([sha256(test[i]).hexdigest() for i in idx], dtype="S64")
            return dict(z=np.concatenate((cal, q), axis=1), ids=ids, hashes=h.reshape(ids.shape))
        first, second = segment(eligible[:6]), segment(eligible[6:12])
        self._prior("external", first["z"], first["ids"])
        np.savez(rt.SECOND, **second)
        self.enterContext(patch.object(rt, "SECOND_SHA256", uci._digest(rt.SECOND)))
        return first, second, segment(eligible[12:16])

    def test_synthetic_heads_new_food_and_reused_letters(self):
        for source in ("food", "letters"):
            ids, q, y = self._legacy(source)
            with patch.object(old, "test_targets", side_effect=AssertionError):
                result = rt.build(source)
            self.assertEqual(set(result), {"ids", "z"})
            np.testing.assert_array_equal(result["ids"], ids)
            np.testing.assert_allclose(result["z"][:, 1280:], q, atol=1e-10)
            np.testing.assert_array_equal(rt.test_targets(source, ids), y)
            with self.assertRaisesRegex(ValueError, "order"):
                rt.test_targets(source, ids[::-1])
            with (rt.CACHE / (source + ".npz")).open("ab") as f:
                f.write(b"changed")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                rt.build(source)

    def test_external_reconstruction_does_not_decode_test_classes(self):
        first, second, expected = self._uci()
        original = uci._targets
        def only_train(items, selected, names):
            self.assertTrue(all("/Train/" in item.filename for item in items))
            return original(items, selected, names)
        with patch.object(uci, "_targets", side_effect=only_train) as calls:
            result = rt.build("external")
            calls.assert_called_once()
        np.testing.assert_allclose(result["z"], expected["z"], atol=1e-10)
        for key in ("ids", "hashes"):
            np.testing.assert_array_equal(result[key], expected[key])
            for prior in (first, second):
                self.assertFalse(np.intersect1d(prior[key], result[key]).size)

    def test_check_both_previous_heads_and_second_archive(self):
        first, second, _ = self._uci()
        for prior in (first, second):
            prior["z"][0, -1] *= -1
            self._prior("external", first["z"], first["ids"])
            np.savez(rt.SECOND, **second)
            with patch.object(rt, "SECOND_SHA256", uci._digest(rt.SECOND)):
                with self.assertRaisesRegex(ValueError, "classifier scores"):
                    rt.build("external")
            prior["z"][0, -1] *= -1
        with rt.SECOND.open("ab") as f:
            f.write(b"modified")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            rt.build("external")

    def test_external_delayed_targets_reject_old_and_misaligned_rows(self):
        first, second, new = self._uci()
        ids, h = new["ids"], new["hashes"]
        np.testing.assert_array_equal(rt.test_targets("external", ids, h), ids % 3)
        np.testing.assert_array_equal(rt.test_targets("external", ids[0], h[0]), ids[0] % 3)
        with patch.object(uci, "_targets", side_effect=AssertionError):
            for bad, hashes in ((first["ids"], first["hashes"]), (second["ids"], second["hashes"]),
                                (ids[::-1], h[::-1]), (ids, None), (ids, h[::-1])):
                with self.assertRaises(ValueError):
                    rt.test_targets("external", bad, hashes)


if __name__ == "__main__":
    unittest.main()
