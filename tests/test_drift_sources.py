"""Verify score construction and delayed target access on synthetic archives only."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from adaptive_study import external as uci
from drift_study import sources
from tests.test_adaptive_external import _png


class DriftSourceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.predictions = root / "predictions"
        self.predictions.mkdir()
        self.rng = np.random.default_rng(952001)
        self.enterContext(patch.multiple(
            sources, ARCHIVE=root / "devanagari.zip", ADAPTIVE=root, REFERENCE=root,
            CLASSES=dict(food=5, letters=4, external=3),
            TEST_ROWS=dict(food=18, letters=21, external=16), REPS=2, CAL=2, QUERY=3))
        self.addCleanup(sources._second_ids.cache_clear)

    def _publish(self, source, z, ids):
        tag = source + "_multiple"
        archive = self.predictions / (tag + ".npz")
        np.savez(archive, ids=ids, **{"source/z": z})
        manifest = {"files": {tag: {"npz": sha256(archive.read_bytes()).hexdigest()}}}
        (sources.ADAPTIVE / "decisions.json").write_text(json.dumps(manifest), encoding="utf-8")
        return archive

    def _uci(self):
        train = self.rng.integers(256, size=(32, 32, 32), dtype=np.uint8)
        test = self.rng.integers(256, size=(16, 32, 32), dtype=np.uint8)
        test[0] = train[0]
        test[1] = test[2]
        with ZipFile(sources.ARCHIVE, "w") as data:
            for name, images in (("Train", train), ("Test", test)):
                for i, image in enumerate(images):
                    folder = f"character_{i % 3 + 1}_mock"
                    data.writestr(f"{uci.PREFIX}{name}/{folder}/{i}.png", _png(image))
        def features(x):
            return x.reshape(len(x), -1)[:, :8].astype(float)
        self.enterContext(patch.multiple(uci, CLASSES=3, FEATURES=8, _features=features,
                          ARCHIVE_SHA256=uci._digest(sources.ARCHIVE),
                          ARCHIVE_BYTES=sources.ARCHIVE.stat().st_size))
        order = np.random.default_rng(891143).permutation(len(train))
        head, blocks = order[4:], order[:4]
        # Exclude the training copy and both members of the test duplicate pair.
        eligible = np.arange(3, len(test))
        old, new = np.random.default_rng(891149).permutation(eligible)[:12].reshape(2, 6)
        fit = uci._fit(train, head, head % 3)
        cal = uci._score(train, blocks, fit).reshape(2, 2, 3)
        def scores(ids):
            query = uci._score(test, ids, fit).reshape(2, 3, 3)
            return np.concatenate([cal, query], axis=1)
        self._publish("external", scores(old), old.reshape(2, 3))
        digests = np.array([sha256(test[i]).hexdigest() for i in new], dtype="S64")
        return new.reshape(2, 3), scores(new), digests.reshape(2, 3)

    def test_build_recreates_head_and_never_uses_test_classes(self):
        ids, z, hashes = self._uci()
        original = uci._targets
        def train_only(items, indices, names):
            self.assertTrue(all("/Train/" in item.filename for item in items))
            self.assertEqual(len(indices), 28)
            return original(items, indices, names)
        with patch.object(uci, "_targets", side_effect=train_only) as decode, \
                patch.object(sources, "test_targets", side_effect=AssertionError):
            data = sources.build("external")
            decode.assert_called_once()
        self.assertEqual(set(data), {"ids", "z", "hashes"})
        np.testing.assert_array_equal(data["ids"], ids)
        np.testing.assert_array_equal(data["hashes"], hashes)
        np.testing.assert_allclose(data["z"], z, atol=1e-10)

    def test_delayed_external_targets_require_registered_ids_and_pixel_hashes(self):
        ids, _, hashes = self._uci()
        np.testing.assert_array_equal(sources.test_targets("external", ids, hashes), ids % 3)
        np.testing.assert_array_equal(sources.test_targets("external", ids[0], hashes[0]), ids[0] % 3)
        for bad, bad_hash in ((ids, None), (ids, hashes[::-1]), (ids[::-1], hashes[::-1]),
                              (ids, hashes.ravel()), (np.array([0]), hashes[:1, 0])):
            with self.assertRaises(ValueError):
                sources.test_targets("external", bad, bad_hash)
        with sources.ARCHIVE.open("ab") as f:
            f.write(b"changed")
        with self.assertRaisesRegex(ValueError, "Changed UCI"):
            sources.test_targets("external", ids, hashes)

    def test_wrong_original_head_fails_even_with_matching_archive_sha(self):
        self._uci()
        z, ids = sources._previous("external")
        for position in (0, 3):
            changed = z.copy()
            changed[0, position] *= -1
            self._publish("external", changed, ids)
            with self.assertRaisesRegex(ValueError, "Rebuilt UCI head"):
                sources.build("external")

    def test_both_legacy_sources_and_new_meter_rows(self):
        for source in ("food", "letters"):
            d, n = sources.CLASSES[source], sources.TEST_ROWS[source]
            z = uci.standardize(self.rng.normal(size=(10, d))).reshape(2, 5, d)
            order = np.random.default_rng(625007).permutation(n)
            ids = order[:6].reshape(2, 3)
            original = self._publish(source, z, ids)
            # There is no reference target archive for this source yet.
            built = sources.build(source)
            self.assertEqual(set(built), {"ids", "z"})
            np.testing.assert_array_equal(built["ids"], ids)
            np.testing.assert_array_equal(built["z"], z)
            y = np.arange(n, dtype=np.uint8) % d
            path = sources.REFERENCE / (source + ".npz")
            np.savez(path, labels=y)
            manifest = {"sha256": {"paired_study/results/" + path.name: uci._digest(path)}}
            (sources.REFERENCE / "release.json").write_text(json.dumps(manifest), encoding="utf-8")
            for selected in (ids, order[6:10].reshape(2, 2), order[6:10].reshape(2, 1, 2)):
                np.testing.assert_array_equal(sources.test_targets(source, selected), y[selected])
            with path.open("ab") as f:
                f.write(b"changed")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                sources.test_targets(source, ids)
            with original.open("ab") as f:
                f.write(b"changed")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                sources.build(source)
            self._publish(source, z, ids[::-1])
            with self.assertRaisesRegex(ValueError, "query order"):
                sources.build(source)

    def test_bad_ids_fail_before_access(self):
        for ids in ([0, 0], [1., 2.], [True], [-1], [18], []):
            with self.assertRaises(ValueError):
                sources.test_targets("food", ids)
        with self.assertRaises(ValueError):
            sources.build("other")


if __name__ == "__main__":
    unittest.main()
