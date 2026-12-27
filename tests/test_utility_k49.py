"""Entirely synthetic Kuzushiji-shaped arrays and a mocked public file server."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from threadpoolctl import threadpool_limits

from utility_study import k49


class K49Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.enterContext(patch.multiple(k49, ROOT=Path(tmp.name), FILES={},
                                         TRAIN=98, TEST=40, CLASSES=3,
                                         REPS=2, CAL=5, DEV=4, QUERY=5, HEAD=64))
        rng = np.random.default_rng(83299)
        self.a = rng.integers(256, size=(98, 28, 28), dtype=np.uint8)
        self.b = rng.integers(256, size=(40, 28, 28), dtype=np.uint8)
        self.a[0] = self.a[1]
        self.b[0] = self.b[1]
        self.b[2] = self.a[0]  # Match to a member of an excluded train pair.
        self.b[3] = self.a[2]
        self.y = np.arange(98, dtype=np.uint8) % 3
        self._file("train-imgs", self.a)
        self._file("test-imgs", self.b)
        self._file("train-labels", self.y)
        order = np.random.default_rng(1034129).permutation(np.arange(2, 98))
        self.cal = order[:10].reshape(2, 5)
        self.dev = order[10:18].reshape(2, 4)
        self.head = order[18:82]
        self.ids = np.random.default_rng(1034151).permutation(np.arange(4, 40))[:10].reshape(2, 5)

    def _file(self, key, a):
        path = k49.ROOT / f"k49-{key}.npz"
        np.savez_compressed(path, a)
        raw = path.read_bytes()
        k49.FILES[key] = (len(raw), sha256(raw).hexdigest())
        return path

    def test_build_without_test_labels_and_direct_ridge_solution(self):
        with threadpool_limits(limits=1):
            batch = k49.build()  # No test label file exists.
            self.assertEqual(set(batch), {"cal", "dev", "dev_y", "query", "ids", "hashes",
                                          "dev_ids", "cal_ids"})
            np.testing.assert_array_equal(batch["cal_ids"], self.cal)
            np.testing.assert_array_equal(batch["dev_ids"], self.dev)
            np.testing.assert_array_equal(batch["dev_y"], self.y[self.dev])
            np.testing.assert_array_equal(batch["ids"], self.ids)
            hashes = [sha256(self.b[i]).hexdigest() for i in self.ids.ravel()]
            np.testing.assert_array_equal(batch["hashes"], np.array(hashes, "S64").reshape(2, 5))

            # Independent dual ridge calculation on explicitly padded synthetic inputs.
            x = k49._features(np.pad(self.a[self.head], ((0, 0), (2, 2), (2, 2))))
            mean, scale = x.mean(0), np.maximum(x.std(0), 1e-6)
            x = (x - mean) / scale
            labels = np.eye(3)[self.y[self.head]]
            target = labels.mean(0)
            coef = x.T @ np.linalg.solve(x @ x.T + len(x) * .01 * np.eye(len(x)), labels - target)
            for name, a, idx in (("cal", self.a, self.cal), ("dev", self.a, self.dev),
                                 ("query", self.b, self.ids)):
                q = k49._features28(a[idx.ravel()])
                expected = k49.standardize((q - mean) / scale @ coef + target)
                self.assertEqual(batch[name].dtype, np.float64)
                np.testing.assert_allclose(batch[name], expected.reshape(*idx.shape, 3), atol=1e-9)

    def test_only_head_and_development_labels_can_change_outputs(self):
        original = k49.build()
        altered = self.y.copy()
        altered[self.cal] = (altered[self.cal] + 1) % 3
        altered[self.dev] = (altered[self.dev] + 1) % 3
        self._file("train-labels", altered)
        after = k49.build()
        np.testing.assert_array_equal(after["dev_y"], altered[self.dev])
        for key in set(after) - {"dev_y"}:
            np.testing.assert_array_equal(after[key], original[key])

    def test_strict_order_before_delayed_targets(self):
        hashes = k49._hashes(self.b)[self.ids]
        for ids, h in ((self.ids[::-1], hashes[::-1]), (self.ids, hashes[:, ::-1]),
                       (self.ids.ravel(), hashes.ravel()), (self.ids.astype(float), hashes),
                       (self.ids, hashes.astype("S63"))):
            with self.assertRaises(ValueError):
                k49.test_targets(ids, h)
        labels = (np.arange(40, dtype=np.uint8) + 2) % 3
        self._file("test-labels", labels)
        np.testing.assert_array_equal(k49.test_targets(self.ids, hashes), labels[self.ids])

    def test_bad_checksum_duplicates_and_empty_class(self):
        file = k49.ROOT / "k49-train-imgs.npz"
        raw = file.read_bytes()
        file.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            k49.build()
        with self.assertRaisesRegex(ValueError, "unique"):
            k49._split(np.zeros(98), np.arange(40))
        with self.assertRaisesRegex(ValueError, "class"):
            k49._fit(self.a, self.head, np.zeros(len(self.head), dtype=int))

    def test_fetch_direct_and_wrapped_files_checks_bytes_without_array_loading(self):
        self._file("test-labels", np.zeros(40, dtype=np.uint8))
        raw = {}
        for file in k49.ROOT.glob("*.npz"):
            raw[file.name] = file.read_bytes()
            file.unlink()
        def fake(url, timeout):
            self.assertIn("datasetVersionNumber=3", url)
            name = url.split("?")[0].split("/")[-1]
            if "imgs" in name:
                body = BytesIO()
                with ZipFile(body, "w") as archive:
                    archive.writestr(name, raw[name])
                body.seek(0)
                return body
            return BytesIO(raw[name])
        with patch.object(k49, "urlopen", side_effect=fake) as requests, \
                patch.object(np, "load", side_effect=AssertionError):
            k49.fetch()
            k49.fetch()
            self.assertEqual(requests.call_count, 4)
        for name, body in raw.items():
            self.assertEqual((k49.ROOT / name).read_bytes(), body)


if __name__ == "__main__":
    unittest.main()
