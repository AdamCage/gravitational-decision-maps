"""Synthetic paired scores only. No cached features, recordings or test labels."""
import json
import pickle
import unittest

import numpy as np
from threadpoolctl import threadpool_info

from adaptive_study.baselines import RADII, _features, _Reject, fit_controls
from paired_study.controls import Entry, LIMIT
from paired_study.profiles import standardize


def _fixture(d, n=2304):
    """Sparse positive and negative errors superposed on small dense noise."""
    rng = np.random.default_rng(632701 + d)
    z = rng.normal(size=(n, d))
    z[np.arange(n), rng.integers(0, d, n)] += 4
    z = standardize(z)
    x = z + .07 * rng.normal(size=z.shape)
    for row in x:
        k = rng.choice([0, 1, 2, 4, 8], p=[.12, .24, .34, .2, .1])
        pos = rng.choice(d, k, replace=False)
        row[pos] += rng.choice([-1., 1.], k, p=[.15, .85]) * rng.uniform(1., 11., k)
    return x, z


class AdaptiveBaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        x, z = _fixture(101)
        cls.x, cls.z = x, z
        cls.models = fit_controls(x[:1024], z[:1024], x[1024:1280], z[1024:1280], 625241)

    def test_api_budget_validation_and_batches(self):
        self.assertEqual(list(self.models), ["mad_reject", "hist_score", "hist_teacher"])
        q = self.x[1024:1280]
        truth = self.z[1024:1280].argmax(1)
        for name, entry in self.models.items():
            with self.subTest(name=name):
                self.assertIsInstance(entry, Entry)
                self.assertLessEqual(entry.size, LIMIT)
                self.assertEqual(entry.size, 8 if name == "mad_reject"
                                 else len(pickle.dumps(entry.predict, protocol=5)))
                json.dumps(entry.config, allow_nan=False)
                y = entry.predict(q)
                self.assertEqual(y.shape, q.shape)
                self.assertTrue(np.isfinite(y).all())
                self.assertEqual(entry.hits, int((y.argmax(1) == truth).sum()))
                np.testing.assert_array_equal(y[:16], entry.predict(q[:16]))
                with self.assertRaises(ValueError):
                    entry.predict(q[:, :-1])

    def test_multi_error_fixture(self):
        q = self.x[1280:]
        truth = self.z[1280:].argmax(1)
        raw = np.mean(q.argmax(1) == truth)
        rates = {name: np.mean(entry.predict(q).argmax(1) == truth)
                 for name, entry in self.models.items()}
        # Regression guard for this fixed artificial workload only.
        self.assertGreater(rates["mad_reject"], raw + .15)
        for name in ("hist_score", "hist_teacher"):
            self.assertGreater(rates[name], rates["mad_reject"] + .05)

    def test_mad_selection_and_tie_order(self):
        q, truth = self.x[1024:1280], self.z[1024:1280].argmax(1)
        def hits(r):
            return int((_Reject(r, 101)(q).argmax(1) == truth).sum())
        self.assertEqual(self.models["mad_reject"].config["radius"], max(RADII, key=hits))
        # Identical received rows make every radius tie.
        x, z = _fixture(12, 72)
        methods = fit_controls(x[:64], z[:64], np.zeros_like(x[64:]), z[64:], 14)
        self.assertEqual(methods["mad_reject"].config["radius"], RADII[0])

    def test_training_is_independent_of_validation_and_inputs_preserved(self):
        x, z = _fixture(13, 144)
        before = (x.copy(), z.copy())
        def pools():
            return {p["prefix"]: p["num_threads"] for p in threadpool_info()}
        original = pools()
        a = fit_controls(x[:96], z[:96], x[96:], z[96:], 111)
        b = fit_controls(x[:96], z[:96], x[96:] * 2, z[96:, ::-1], 111)
        for name in ("hist_score", "hist_teacher"):
            np.testing.assert_array_equal(a[name].predict(x), b[name].predict(x))
        self.assertEqual(pools(), original)
        np.testing.assert_array_equal(x, before[0])
        np.testing.assert_array_equal(z, before[1])

    def test_feature_symmetry_ties_and_zero_mad(self):
        q = np.array([[1., 1., 0., -1.], [0., 0., 0., 40.]])
        perm = [3, 0, 2, 1]
        f = _features(q).reshape(*q.shape, -1)
        self.assertTrue(np.isfinite(f).all())
        np.testing.assert_array_equal(f[0, 0], f[0, 1])
        np.testing.assert_array_equal(f[:, perm], _features(q[:, perm]).reshape(f.shape))
        np.testing.assert_array_equal(_Reject(4., 4)(q)[1], np.zeros(4))

    def test_invalid_inputs(self):
        x, z = _fixture(11, 64)
        for a, b, q, t, seed in (
                (x[:-1], z, x, z, 1), (x, z + 1, x, z, 1), (x, z, x, z[:, 1:], 1),
                (x, z, x * np.nan, z, 1), (x, z, x, z, -1), (x, z, x, z, False)):
            with self.assertRaises(ValueError):
                fit_controls(a, b, q, t, seed)


if __name__ == "__main__":
    unittest.main()
