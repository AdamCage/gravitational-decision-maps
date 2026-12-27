"""Reproduce the two contiguous query slices using synthetic images only."""
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

from utility_study import extension_source as ext, k49


class ExtensionSourceTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(411)
        train = rng.integers(256, size=(100, 28, 28), dtype=np.uint8)
        test = rng.integers(256, size=(42, 28, 28), dtype=np.uint8)
        train[0] = train[1]
        test[0] = test[1]
        test[2] = train[0]  # Match even though both train copies are excluded.
        test[3] = train[3]
        self.files = {"train-imgs": train, "test-imgs": test,
                      "train-labels": np.arange(100, dtype=np.uint8) % 3}
        self.load = self.enterContext(patch.object(k49, "_load", side_effect=self.files.__getitem__))
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.multiple(k49, ROOT=Path(tmp), CLASSES=3, REPS=2, CAL=5,
                                         DEV=4, HEAD=64, QUERY=5))
        self.enterContext(patch.multiple(ext, FIRST=Path(tmp)/"first.npz", REPS=5, FIRST_SHA256=""))
        self.before = k49.build()
        self._save()
        self.load.reset_mock()
        order = np.random.default_rng(1034151).permutation(np.arange(4, 42))
        np.testing.assert_array_equal(self.before["ids"].ravel(), order[:10])
        self.ids = order[10:35].reshape(5, 5)
        self.hashes = np.array([sha256(test[i].tobytes()).hexdigest()
                                for i in self.ids.ravel()], "S64").reshape(5, 5)

    def _save(self):
        np.savez_compressed(ext.FIRST, **self.before)
        ext.FIRST_SHA256 = sha256(ext.FIRST.read_bytes()).hexdigest()

    def test_one_fit_exact_disjoint_slice(self):
        with patch.object(k49, "_fit", wraps=k49._fit) as fit:
            data = ext.build()
            fit.assert_called_once()
        self.assertEqual(set(data), {"ids", "hashes", "query"})
        self.assertEqual(data["hashes"].dtype, np.dtype("S64"))
        self.assertEqual(data["query"].dtype, np.float64)
        np.testing.assert_array_equal(data["ids"], self.ids)
        np.testing.assert_array_equal(data["hashes"], self.hashes)
        self.assertNotIn(("test-labels",), [call.args for call in self.load.call_args_list])
        train, test = self.files["train-imgs"], self.files["test-imgs"]
        rows = np.random.default_rng(1034129).permutation(np.arange(2, 100))[18:82]
        with threadpool_limits(limits=1):
            head = k49._fit(train, rows, self.files["train-labels"][rows])
            expected = k49._score(test, self.ids, head)
        np.testing.assert_array_equal(data["query"], expected)

    def test_exact_reproduction_of_each_array_even_if_digest_is_updated(self):
        for key, a in self.before.items():
            with self.subTest(key=key):
                original = a.copy()
                if key == "hashes":
                    a.flat[0] = b"wrong"
                elif a.dtype.kind == "f":
                    a.flat[0] = np.nextafter(a.flat[0], np.inf)
                else:
                    a.flat[0] += 1
                self._save()
                with self.assertRaisesRegex(ValueError, "array: " + key):
                    ext.build()
                a[:] = original

    def test_digest_and_count(self):
        with patch.object(ext, "FIRST_SHA256", "0"*64), self.assertRaisesRegex(ValueError, "SHA"):
            ext.build()
        with patch.object(ext, "REPS", 6), self.assertRaisesRegex(ValueError, "Insufficient"):
            ext.build()

    def test_full_order_and_hashes_required_before_opening_labels(self):
        ids, h = self.ids, self.hashes
        # A load of test-labels would raise KeyError even in a failing call.
        for bad, hashes in ((ids[::-1], h[::-1]), (ids, h[:, ::-1]),
                            (ids[:-1], h[:-1]), (ids.astype(float), h),
                            (ids, h.astype("S63")), (ids.ravel(), h.ravel())):
            with self.assertRaises(ValueError):
                ext.test_targets(bad, hashes)
        self.assertNotIn(("test-labels",), [call.args for call in self.load.call_args_list])
        labels = self.files["test-labels"] = (np.arange(42) + 2) % 3
        y = ext.test_targets(ids, h)
        self.assertEqual(y.dtype, np.uint8)
        np.testing.assert_array_equal(y, labels[ids])
        self.load.assert_called_with("test-labels")


if __name__ == "__main__":
    unittest.main()
