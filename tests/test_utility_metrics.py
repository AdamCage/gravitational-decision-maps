"""Synthetic paired counts only. No fitted model, labels file or device."""

from itertools import product
import json
import unittest

import numpy as np

from utility_study.metrics import compare


def _fixture(n=3):
    rng = np.random.default_rng(319571)
    a, b, y = rng.integers(0, 4, size=(3, 5, 16, n), dtype=np.uint8)
    pa, pb = rng.choice(np.array([0, 1, 2, 4, 8], dtype=np.uint8), size=(2, 5, 16))
    return a, b, y, pa, pb


def _percentiles(x):
    return np.percentile(x, [2.5, 97.5], method="linear")


class UtilityMetricTests(unittest.TestCase):
    def test_direct_window_and_pair_resampling_and_ordered_fit_draws(self):
        a, b, y, pa, pb = _fixture()
        price = .75
        result = compare(a, b, y, pa, pb, price)
        n = y.size
        for width, seed, key in ((16, 1037421, "ci95_pp"), (8, 1037479, "paired2_ci95_pp")):
            indices = np.random.default_rng(seed).integers(width, size=(5, 10000, width))

            def totals(array):
                sections = array.reshape(5, width, -1)
                return sections[np.arange(5)[:, None, None], indices].sum((0, 2, 3), dtype=np.int64)

            ca, cb = totals(a == y), totals(b == y)
            qa, qb = totals(pa), totals(pb)
            value = (ca-price*qa)-(cb-price*qb)
            np.testing.assert_array_equal(result[key], _percentiles(100.*value/n))
            if width == 16:
                np.testing.assert_array_equal(result["accuracy_ci95_pp"], _percentiles(100.*(ca-cb)/n))
                throughput = ca/(n+qa)-cb/(n+qb)
                np.testing.assert_allclose(result["throughput_ci95_pp"], _percentiles(100.*throughput),
                                           atol=1e-12, rtol=0.)
        # Enumerate ordered samples independently, including simultaneous repeats.
        ids = np.array(list(product(range(5), repeat=5)))
        ha = (a[ids] == y[ids]).sum(axis=(1, 2, 3)) - price*pa[ids].sum(axis=(1, 2))
        hb = (b[ids] == y[ids]).sum(axis=(1, 2, 3)) - price*pb[ids].sum(axis=(1, 2))
        np.testing.assert_array_equal(result["fits_ci95_pp"], _percentiles(100.*(ha-hb)/n))
        expected = [100.*((a[i] == y[i]).sum()-(b[i] == y[i]).sum()
                          - price*(int(pa[i].sum())-int(pb[i].sum())))/y[i].size for i in range(5)]
        np.testing.assert_allclose(result["by_replicate_pp"], expected)
        self.assertAlmostEqual(result["utility_pp"], np.mean(expected))
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)

    def test_known_answers_and_cost_units(self):
        a = np.tile([0, 0, 0, 1], (5, 16, 1))
        b = np.tile([0, 1, 2, 0], (5, 16, 1))
        y = np.zeros_like(a)
        p = np.ones((5, 16), dtype=np.uint8)
        out = compare(a, b, y, 2*p, p, .5)
        self.assertEqual((out["wins"], out["losses"], out["changed"]), (160, 80, 240))
        self.assertEqual(out["delta_pp"], 25.)
        self.assertEqual(out["utility_pp"], 12.5)
        self.assertAlmostEqual(out["throughput_pp"], 10.)
        self.assertEqual(out["by_replicate_pp"], [12.5]*5)
        for key in ("ci95_pp", "paired2_ci95_pp", "fits_ci95_pp"):
            self.assertEqual(out[key], [12.5]*2)
        self.assertEqual(out["accuracy_ci95_pp"], [25.]*2)
        np.testing.assert_allclose(out["throughput_ci95_pp"], [10.]*2)

    def test_probe_cost_is_resampled_with_its_correct_predictions(self):
        # Each additional probe gains exactly one correct answer at unit price.
        a = np.zeros((5, 16, 8), dtype=np.uint8)
        p = np.tile([0, 1, 2, 4, 8, 1, 4, 0], (5, 2))
        b = (np.arange(8) < p[:, :, None]).astype(np.uint8)
        result = compare(a, b, a, p, 0*p, 1.)
        self.assertGreater(result["delta_pp"], 0.)
        self.assertEqual(result["utility_pp"], 0.)
        for k in ("ci95_pp", "paired2_ci95_pp", "fits_ci95_pp"):
            self.assertEqual(result[k], [0., 0.])
        self.assertGreater(result["accuracy_ci95_pp"][0], 0.)

    def test_recompute_pooled_ratio_not_average_of_window_rates(self):
        a = np.zeros((5, 16, 2), dtype=int)
        b = np.ones_like(a)
        p = np.tile([0, 8], (5, 8))
        r = compare(a, b, a, p, 0*p, 0.)
        self.assertAlmostEqual(r["throughput_pp"], 100.*2/(2+4))
        self.assertNotAlmostEqual(r["throughput_pp"], 50.*(1+2/10))
        self.assertEqual(r["utility_pp"], 100.)
        self.assertEqual(r["ci95_pp"], [100., 100.])
        self.assertLess(r["throughput_ci95_pp"][0], r["throughput_pp"])
        self.assertGreater(r["throughput_ci95_pp"][1], r["throughput_pp"])

    def test_reversal_and_zero_price(self):
        a, b, y, pa, pb = _fixture(n=5)
        direct = compare(a, b, y, pa, pb, .3)
        reverse = compare(b, a, y, pb, pa, .3)
        free = compare(a, b, y, pa, pb, np.float32(0.))
        for key in ("delta_pp", "throughput_pp", "utility_pp"):
            self.assertAlmostEqual(direct[key], -reverse[key])
        self.assertEqual(direct["wins"], reverse["losses"])
        self.assertEqual(direct["changed"], reverse["changed"])
        self.assertEqual(free["throughput_pp"], direct["throughput_pp"])
        self.assertEqual(free["delta_pp"], free["utility_pp"])
        self.assertEqual(free["ci95_pp"], free["accuracy_ci95_pp"])
        for key in ("ci95_pp", "paired2_ci95_pp", "fits_ci95_pp",
                    "accuracy_ci95_pp", "throughput_ci95_pp"):
            np.testing.assert_allclose(direct[key], -np.array(reverse[key][::-1]), atol=1e-10)
        self.assertEqual(direct, compare(a, b, y, pa, pb, .3))

    def test_dependence_respected_by_pair_and_fit_intervals(self):
        y = np.zeros((5, 16, 1), dtype=int)
        a = y.copy()
        a[:, ::2] = 1
        p = np.zeros((5, 16), dtype=int)
        out = compare(a, 1-a, y, p, p, 1.)
        self.assertEqual(out["paired2_ci95_pp"], [0., 0.])
        self.assertEqual(out["fits_ci95_pp"], [0., 0.])
        self.assertLess(out["ci95_pp"][0], 0.)
        a[:] = 0
        a[2:] = 1
        out = compare(a, 1-a, y, p, p, 1.)
        self.assertEqual(out["ci95_pp"], [-20., -20.])
        self.assertLess(out["fits_ci95_pp"][0], -20.)
        self.assertGreater(out["fits_ci95_pp"][1], -20.)

    def test_no_unsigned_wrap_and_no_clipping_of_utility(self):
        y = np.full((5, 16, 1), 2**63-2, dtype=np.uint64)
        b = np.full(y.shape, 2**63-3, dtype=np.int64)
        p = np.zeros((5, 16), dtype=np.uint8)
        result = compare(y, b, y, p, p+8, 1)
        self.assertEqual(result["wins"], 80)
        self.assertEqual(result["utility_pp"], 900.)
        self.assertEqual(result["throughput_pp"], 100.)
        self.assertEqual(compare(b, y, y, p+8, p, 1)["utility_pp"], -900.)
        self.assertEqual(compare(y, b, y, p, p, 1e308)["utility_pp"], 100.)

    def test_invalid_inputs(self):
        arrays = list(_fixture())
        for i, array in enumerate(arrays):
            bad_shapes = [array[:-1], array[:, :-1], array[..., :0], array[..., None]]
            for bad in (*bad_shapes, array.astype(bool), array.astype(float), -np.ones_like(array, dtype=int)):
                args = arrays.copy()
                args[i] = bad
                with self.subTest(field=i, shape=bad.shape, dtype=bad.dtype), self.assertRaises(ValueError):
                    compare(*args, 1.)
        for n in (3, 5, 6, 7, 9):
            for i in (3, 4):
                args = arrays.copy()
                args[i] = np.full((5, 16), n)
                with self.assertRaises(ValueError):
                    compare(*args, 1.)
        for price in (-1, np.nan, np.inf, -np.inf, True, np.bool_(False), "1", [1], None, 2j):
            with self.subTest(price=price), self.assertRaises(ValueError):
                compare(*arrays, price)
        with self.assertRaises(ValueError):
            compare(*_fixture(n=0), 0.)


if __name__ == "__main__":
    unittest.main()
