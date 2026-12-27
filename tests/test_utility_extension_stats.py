"""Independent checks for extension inference using only artificial decisions."""

from itertools import product
import json
import unittest

import numpy as np

from utility_study.extension_stats import compare


SHAPE = (30, 16, 64)
PRICE = 1/16


def synthetic():
    rng = np.random.default_rng(815357)
    a, b, y = rng.integers(0, 7, (3, *SHAPE), dtype=np.uint8)
    pa, pb = rng.choice([0, 1, 2, 4, 8], size=(2, 30, 16)).astype(np.uint8)
    return a, b, y, pa, pb


def bounds(values):
    return np.percentile(values, [2.5, 97.5], method="linear")


class ExtensionStatsTests(unittest.TestCase):
    def test_all_intervals_against_direct_resampling(self):
        a, b, y, pa, pb = synthetic()
        for value in (a, b, y, pa, pb):
            value.flags.writeable = False
        result = compare(a, b, y, pa, pb, PRICE)
        ha, hb = (a == y).sum(2), (b == y).sum(2)
        q = (ha-PRICE*pa)-(hb-PRICE*pb)
        count = y.size
        self.assertAlmostEqual(result["delta_pp"], 100.*(ha.sum()-hb.sum())/count)
        self.assertAlmostEqual(result["utility_pp"], 100.*q.sum()/count)
        self.assertAlmostEqual(result["throughput_pp"],
                               100.*(ha.sum()/(count+pa.sum())-hb.sum()/(count+pb.sum())))
        by_rep = 100.*q.sum(1)/(16*64)
        np.testing.assert_array_equal(result["by_replicate_pp"], by_rep)
        group_net = np.array([q[np.arange(30) % 5 == j].sum() for j in range(5)])
        np.testing.assert_array_equal(result["by_calibration_pp"], 100.*group_net/(6*16*64))

        runs = np.random.default_rng(1039721).integers(30, size=(10000, 30))

        def pooled(table):
            return table.sum(1)[runs].sum(1)

        net = pooled(q)
        accuracy = pooled(ha)-pooled(hb)
        efficiency = pooled(ha)/(count+pooled(pa))-pooled(hb)/(count+pooled(pb))
        np.testing.assert_array_equal(result["ci95_pp"], bounds(100.*net/count))
        np.testing.assert_array_equal(result["accuracy_ci95_pp"], bounds(100.*accuracy/count))
        np.testing.assert_allclose(result["throughput_ci95_pp"], bounds(100.*efficiency),
                                   atol=1e-12, rtol=0.)

        ordered = np.asarray(list(product(range(5), repeat=5)))
        aggregate = group_net[ordered].sum(1)
        np.testing.assert_array_equal(result["fits_ci95_pp"], bounds(100.*aggregate/count))
        pairs = np.random.default_rng(1039741).integers(8, size=(30, 10000, 8))
        direct = np.zeros(10000)
        for i in range(30):
            direct += (q[i, 2*pairs[i]]+q[i, 2*pairs[i]+1]).sum(1)
        np.testing.assert_array_equal(result["paired2_ci95_pp"], bounds(100.*direct/count))
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)

    def test_shared_calibrations_are_residue_classes_not_contiguous_groups(self):
        y = np.zeros(SHAPE, dtype=int)
        a = np.ones_like(y)
        a[::5] = 0
        p = np.zeros(SHAPE[:2], dtype=int)
        result = compare(a, 1-a, y, p, p, PRICE)
        self.assertEqual(result["by_calibration_pp"], [100., -100., -100., -100., -100.])
        self.assertEqual(result["by_replicate_pp"], result["by_calibration_pp"]*6)
        self.assertEqual(result["paired2_ci95_pp"], [-60., -60.])
        self.assertGreater(result["fits_ci95_pp"][1], result["ci95_pp"][1])

        # Each group now contains three winning and three losing repeats.
        a[:15] = 0
        a[15:] = 1
        result = compare(a, 1-a, y, p, p, PRICE)
        self.assertEqual(result["by_calibration_pp"], [0.]*5)
        self.assertEqual(result["fits_ci95_pp"], [0., 0.])
        self.assertLess(result["ci95_pp"][0], 0.)
        self.assertGreater(result["ci95_pp"][1], 0.)

    def test_paired_windows_stay_together_within_each_repeat(self):
        a = np.zeros(SHAPE, dtype=int)
        y = a.copy()
        p = np.zeros(SHAPE[:2], dtype=np.uint8)
        a[:, ::2] = 1
        r = compare(a, 1-a, y, p, p, PRICE)
        self.assertEqual(r["paired2_ci95_pp"], [0., 0.])
        a[:, :8] = 1
        a[:, 8:] = 0
        r = compare(a, 1-a, y, p, p, PRICE)
        self.assertEqual(r["ci95_pp"], [0., 0.])
        self.assertLess(r["paired2_ci95_pp"][0], 0.)
        self.assertGreater(r["paired2_ci95_pp"][1], 0.)

    def test_paired_charges_exactly_offset_gains_at_the_registered_price(self):
        a = np.zeros(SHAPE, dtype=np.uint8)
        b = a.copy()
        p = np.zeros(SHAPE[:2], dtype=np.uint8)
        # Each selected pair has 16 extra probes and exactly one extra hit.
        p[::2, :8] = 8
        b[::2, :8:2, 0] = 1
        b[:, :, 1] = 2
        y = a.copy()
        y[:, :, 1] = 3  # wrong-to-wrong changes do not affect either utility
        r = compare(a, b, y, p, p*0, PRICE)
        self.assertEqual((r["wins"], r["losses"], r["changed"]), (60, 0, 540))
        self.assertEqual(r["utility_pp"], 0.)
        self.assertGreater(r["delta_pp"], 0.)
        self.assertLess(r["throughput_pp"], 0.)
        for k in ("ci95_pp", "fits_ci95_pp", "paired2_ci95_pp"):
            self.assertEqual(r[k], [0., 0.])

    def test_reversal_and_zero_price(self):
        a, b, y, pa, pb = synthetic()
        r = compare(a, b, y, pa, pb, PRICE)
        reverse = compare(b, a, y, pb, pa, PRICE)
        free = compare(a, b, y, pa, pb, 0.)
        self.assertEqual(r["wins"], reverse["losses"])
        self.assertEqual(r["changed"], reverse["changed"])
        self.assertEqual(r["throughput_pp"], free["throughput_pp"])
        self.assertEqual(free["utility_pp"], r["delta_pp"])
        self.assertEqual(free["ci95_pp"], r["accuracy_ci95_pp"])
        for k in ("ci95_pp", "fits_ci95_pp", "paired2_ci95_pp",
                  "accuracy_ci95_pp", "throughput_ci95_pp"):
            np.testing.assert_allclose(r[k], -np.asarray(reverse[k][::-1]), atol=1e-10)
        self.assertEqual(r, compare(a, b, y, pa, pb, PRICE))

    def test_strict_shapes_nonnegative_classes_budgets_and_price(self):
        arrays = list(synthetic())
        for i, a in enumerate(arrays):
            for bad in (a[:-1], a[:, :-1], a[..., :-1], a.astype(bool),
                        a.astype(float), -np.ones_like(a, dtype=int)):
                args = arrays.copy()
                args[i] = bad
                with self.subTest(field=i, shape=bad.shape, dtype=bad.dtype), self.assertRaises(ValueError):
                    compare(*args, PRICE)
        for i in (3, 4):
            for k in (3, 5, 7, 9):
                args = arrays.copy()
                args[i] = np.full(SHAPE[:2], k)
                with self.assertRaises(ValueError):
                    compare(*args, PRICE)
        for price in (-1., True, np.nan, np.inf, "1/16", None):
            with self.assertRaises(ValueError):
                compare(*arrays, price)


if __name__ == "__main__":
    unittest.main()
