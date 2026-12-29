"""Offline tests on synthetic arrays. No real Test label file is opened."""
from hashlib import sha256
import unittest
from unittest.mock import patch

import numpy as np

from regime_study import sources as s


class TestRegimeSources(unittest.TestCase):
    def test_compress_literal_groups_and_previous_extension(self):
        def pack(codes, width):
            bits = sum(k << (width*i) for i, k in enumerate(codes))
            return bits.to_bytes((len(codes)*width+7)//8, "little")
        header = b"\x1f\x9d\x90"
        self.assertEqual(s._uncompress(header + pack([65, 66, 257, 259], 9)), b"ABABABA")
        stream = pack(list(range(256)), 9) + pack([67, 68, 69], 10)
        self.assertEqual(s._uncompress(header + stream), bytes(range(256)) + b"CDE")
        stream = pack([65, 256, 0, 0, 0, 0, 0, 0], 9) + pack([66, 67], 9)
        self.assertEqual(s._uncompress(header + stream), b"ABC")
        with self.assertRaises(ValueError):
            s._uncompress(header + pack([399], 9))

    def test_isolet_features_ignore_the_class_column(self):
        x = b"-0.0000," * 617
        data = s._isolet_features([x+b"poison", x+b"3."])
        self.assertEqual(data.shape, (2, 617))
        self.assertFalse(np.signbit(data).any())
        np.testing.assert_array_equal(s._isolet_targets([x+b"1.", x+b"26."], np.array([[1, 0]])),
                                      [[25, 0]])
        with self.assertRaises(ValueError):
            s._isolet_targets([x+b"99."], np.array([0]))

    def test_unique_removes_train_matches_even_if_train_is_duplicated(self):
        i, j = s._unique(np.array([1, 3, 3, 7]), np.array([2, 2, 3, 4, 7, 9]))
        np.testing.assert_array_equal(i, [0, 3])
        np.testing.assert_array_equal(j, [3, 5])

    def test_split_is_label_free_and_locked(self):
        source = "isolet"
        x = np.arange(3300).reshape(-1, 1)
        test = np.arange(9000, 10400).reshape(-1, 1)
        a = np.random.default_rng(s.SEEDS[source][0]).permutation(len(x))
        b = np.random.default_rng(s.SEEDS[source][1]).permutation(len(test))[:1280]
        signature = sha256(np.r_[a[3200:], a[:3200], b].astype("<i8").tobytes()).hexdigest()
        with patch.dict(s.PARTITIONS, {source: signature}):
            fit, cal, ids = s._split(source, x, test)
            self.assertEqual(cal.shape, (5, 640))
            self.assertEqual(len(fit), 100)
            self.assertFalse(len(np.intersect1d(fit, cal)))
            self.assertEqual(np.unique(cal).size, cal.size)
            np.testing.assert_array_equal(ids.ravel(), b)
            with self.assertRaises(ValueError):
                s._split(source, x, np.vstack((x[0], test)))

    def test_both_heads_use_only_training_statistics(self):
        rng = np.random.default_rng(1281)
        x, y = rng.normal(size=(80, 6)), np.tile(np.arange(4), 20)
        x[:, -1] = 0.
        q = rng.normal(size=(13, 6))
        for head in s.HEADS:
            z = s._scores(x, y, q, 4, head)
            second = s._scores(x, y, np.vstack((q, q*1e4)), 4, head)
            np.testing.assert_allclose(z, second[:len(q)], atol=1e-12)
            np.testing.assert_allclose(z.mean(1), 0., atol=1e-12)
            np.testing.assert_allclose((z*z).mean(1), 1., atol=1e-12)
            with self.assertRaises(ValueError):
                s._scores(x, y, q, 5, head)

    def test_build_uses_no_test_targets(self):
        rng = np.random.default_rng(1857)
        x = rng.normal(size=(3400, 8))
        test = rng.normal(size=(5120, 8))
        fit = np.arange(200)
        cal = np.arange(200, 3400).reshape(5, 640)
        ids = np.arange(5120).reshape(5, 1024)
        def targets(split, idx):
            self.assertEqual(split, "train")
            np.testing.assert_array_equal(idx, fit)
            return idx % 10
        with patch.object(s, "_fashion_images", side_effect=[x, test]), \
                patch.object(s, "_split", return_value=(fit, cal, ids)), \
                patch.object(s, "_fashion_targets", side_effect=targets):
            batch = s._build("fashion", "ridge", s._inputs("fashion"))
        with patch.dict(s.DIGESTS, {("fashion", "ridge"): s._digest(batch)}):
            s._validate("fashion", "ridge", batch)
            with self.assertRaises(ValueError):
                s._validate("fashion", "ridge", dict(batch, labels=ids))
            with self.assertRaises(ValueError):
                s._validate("fashion", "ridge", dict(batch, ids=ids[:, ::-1]))
            with self.assertRaises(ValueError):
                s._validate("fashion", "ridge", dict(batch, z_test=-batch["z_test"]))

    def test_synthetic_label_join_and_bad_inputs(self):
        ids = np.array([[2, 0], [1, 3]])
        rows = [b"unused," + str(i+1).encode() for i in range(4)]
        with patch.object(s, "_split", return_value=(None, None, ids)), \
                patch.object(s, "_isolet", return_value=(None, None, None, rows)):
            np.testing.assert_array_equal(s.labels("isolet"), ids)
        with self.assertRaises(ValueError):
            s.load("unknown", "ridge")
        with self.assertRaises(ValueError):
            s.load("isolet", "unknown")
        with self.assertRaises(ValueError):
            s.labels("unknown")


if __name__ == "__main__":
    unittest.main()
