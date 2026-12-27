"""Offline tests for the Devanagari score source. All labels here are synthetic."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile
from zlib import compress, crc32

import numpy as np
from threadpoolctl import threadpool_limits

from adaptive_study import external as ext


def _png(pixels, filter_id=1):
    def chunk(tag, data):
        return len(data).to_bytes(4, "big") + tag + data + crc32(tag+data).to_bytes(4, "big")

    rows = np.diff(pixels, axis=1, prepend=np.zeros((32, 1), dtype=np.uint8))
    raw = b"".join(bytes([filter_id]) + row.tobytes() for row in rows)
    header = bytes.fromhex("00000020000000200800000000")
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", compress(raw)) + chunk(b"IEND", b""))


class TestAdaptiveExternal(unittest.TestCase):
    def test_sub_filter_wraps_in_both_directions(self):
        image = np.random.default_rng(1).integers(256, size=(32, 32), dtype=np.uint8)
        np.testing.assert_array_equal(ext._pixels(_png(image)), image)
        with self.assertRaisesRegex(ValueError, "PNG filter"):
            ext._pixels(_png(image, 0))

    def test_drop_complete_repeat_groups_before_sampling(self):
        a = np.array(list("aabcdeffghij"))
        b = np.array(list("afgzxxywm"))
        head, blocks, ids, info = ext._split(a, b, (2, 2), 4)
        kept = np.r_[a[head], a[blocks.ravel()], b[ids]]
        self.assertEqual(len(np.unique(kept)), len(kept))
        self.assertEqual(set(a[head]) | set(a[blocks.ravel()]), set("bcdeghij"))
        self.assertEqual(set(b[ids]), set("zywm"))
        self.assertEqual(info, dict(removed_train=4, removed_test=5, eligible_test=4, head_rows=4))
        h2, b2, i2, _ = ext._split(a, b, (2, 2), 4)
        for left, right in ((head, h2), (blocks, b2), (ids, i2)):
            np.testing.assert_array_equal(left, right)
        with self.assertRaisesRegex(ValueError, "Not enough"):
            ext._split(a, b, (2, 2), 5)

    def test_gradient_votes_and_pooling(self):
        horizontal = np.broadcast_to(np.arange(32, dtype=np.uint8), (32, 32))
        x = ext._features(np.stack([horizontal, horizontal[:, ::-1]]))
        self.assertEqual(x.shape, (2, 640))
        hist = x[:, :576].reshape(2, 64, 9)
        self.assertTrue(np.all(hist[:, :, 0] > .8))
        np.testing.assert_allclose(hist[:, :, 1:], 0, atol=1e-6)
        np.testing.assert_allclose(x[:, 576], [1.5/255, 29.5/255], atol=1e-7)

    def test_centered_ridge_matches_direct_fit_and_ignores_non_head_rows(self):
        rng = np.random.default_rng(381)
        x = rng.normal(size=(1300, 7))
        x[:, -1] = 0
        head = rng.permutation(len(x))[:1200]
        y = np.arange(1200) % 3
        with (patch.object(ext, "FEATURES", 7), patch.object(ext, "CLASSES", 3),
              patch.object(ext, "_features", lambda x: x), threadpool_limits(limits=1)):
            fit = ext._fit(x, head, y)
            altered = x.copy()
            altered[~np.isin(np.arange(len(x)), head)] = 100
            fit2 = ext._fit(altered, head, y)
            for before, after in zip(fit, fit2, strict=True):
                np.testing.assert_array_equal(before, after)
            scores = ext._score(x, np.arange(len(x)), fit)
        mean, sd = x[head].mean(0), np.maximum(x[head].std(0), 1e-6)
        u = (x[head]-mean)/sd
        targets = np.eye(3)[y]
        coef = np.linalg.solve(u.T@u + ext.RIDGE*len(head)*np.eye(7),
                               u.T@(targets-targets.mean(0)))
        expected = ext.standardize(((x-mean)/sd) @ coef + targets.mean(0))
        np.testing.assert_allclose(scores, expected, atol=1e-10)
        np.testing.assert_allclose(scores.mean(axis=1), 0, atol=1e-12)
        np.testing.assert_allclose(np.mean(scores**2, axis=1), 1, atol=1e-12)

    def test_delayed_labels_verify_pixel_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp)/"source.zip"
            names = ["character_1_a", "character_2_b"]
            images = [np.full((32, 32), i, dtype=np.uint8) for i in range(2)]
            with ZipFile(archive, "w") as data:
                for part in ("Train", "Test"):
                    for i, name in enumerate(names):
                        data.writestr(f"{ext.PREFIX}{part}/{name}/0.png", _png(images[i]))
            ids = np.array([1, 0])
            hashes = np.array([sha256(images[i]).hexdigest() for i in ids], dtype="S64")
            meta = dict(class_names=names, test_sha256=sha256(hashes).hexdigest())
            batch = ext.Batch(np.empty(0), np.empty(0), np.empty(0), ids, hashes, meta, archive)
            with (patch.object(ext, "CLASSES", 2), patch.object(ext, "QUERY", 2),
                  patch.object(ext, "ARCHIVE_SHA256", ext._digest(archive))):
                np.testing.assert_array_equal(ext.labels(batch), ids)
                with self.assertRaisesRegex(ValueError, "Changed test order"):
                    ext.labels(replace(batch, test_ids=ids[::-1]))

    def test_changed_archive_rejected_before_decode(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp)/"devanagari.zip").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "archive has changed"):
                ext.inputs(tmp)


if __name__ == "__main__":
    unittest.main()
