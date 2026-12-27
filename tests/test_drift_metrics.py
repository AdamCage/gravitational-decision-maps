"""Model-free checks on synthetic state traces and paired prediction cubes."""
from itertools import product
import json
import unittest

import numpy as np

from drift_study.metrics import compare, detection, transitions


class AlarmMetricsTests(unittest.TestCase):
    def test_pooled_alarm_counts_delays_and_recoveries(self):
        states = np.array([[1, 2, 2, 0, 0, 0, 3, 0],
                           [0, 0, 1, 1, 2, 2, 0, 0]], dtype=np.uint8)
        flags = np.array([[0, 0, 1, 1, 0, 0, 0, 1],
                          [1, 0, 1, 1, 0, 1, 0, 0]], dtype=bool)
        r = detection(states, flags)
        self.assertEqual(r["confusion"], dict(tp=4, fp=3, tn=5, fn=4))
        self.assertEqual(r["sensitivity"], .5)
        self.assertEqual(r["false_alarm_rate"], 3/8)
        self.assertEqual(r["specificity"], 5/8)
        self.assertEqual(r["balanced_accuracy"], 9/16)
        self.assertEqual((r["episodes"], r["detected"], r["missed"]), (3, 2, 1))
        self.assertEqual(r["lengths"], [3, 1, 4])
        self.assertEqual(r["delays"], [2, None, 0])
        self.assertEqual(r["mean_delay"], 1.)
        self.assertEqual(r["median_delay"], 1.)
        self.assertEqual(r["within_two_rate"], 1/3)
        self.assertEqual((r["returns"], r["return_missed"]), (3, 1))
        self.assertEqual(r["return_lengths"], [3, 1, 2])
        self.assertEqual(r["return_delays"], [1, None, 0])
        self.assertEqual(r["mean_return_delay"], .5)
        self.assertEqual(r["median_return_delay"], .5)
        self.assertEqual(r["return_within_two_rate"], 2/3)
        self.assertEqual(r["by_replicate"][1]["sensitivity"], .75)
        self.assertEqual(r["by_replicate"][0]["within_two_rate"], 0.)
        self.assertEqual(json.loads(json.dumps(r, allow_nan=False)), r)

    def test_undefined_rates_and_independent_restarts(self):
        flags = np.array([[True], [False], [True]])
        stable = detection(np.zeros((3, 1), dtype=int), flags)
        self.assertEqual(stable["episodes"], 0)
        self.assertEqual(stable["returns"], 0)
        for key in ("sensitivity", "balanced_accuracy", "within_two_rate", "mean_delay",
                    "median_delay", "return_within_two_rate", "mean_return_delay"):
            self.assertIsNone(stable[key])
        changed = detection(np.ones((3, 1), dtype=int), flags)
        self.assertEqual(changed["delays"], [0, None, 0])
        self.assertEqual(changed["within_two_rate"], 2/3)
        self.assertIsNone(changed["false_alarm_rate"])
        self.assertIsNone(changed["specificity"])
        self.assertIsNone(changed["by_replicate"][1]["mean_delay"])
        self.assertEqual(changed["by_replicate"][1]["within_two_rate"], 0.)

    def test_exact_transitions_are_stricter_than_change_timing(self):
        states = [[0, 1, 2, 2, 0], [1, 1, 0, 0, 2]]
        predicted = [[0, 1, 3, 2, 0], [2, 2, 0, 1, 1]]
        r = transitions(states, predicted)
        self.assertEqual(r["timing"]["confusion"], dict(tp=4, fp=2, tn=1, fn=1))
        self.assertEqual((r["true_changes"], r["predicted_changes"]), (5, 6))
        self.assertEqual((r["exact_changes"], r["wrong_pair"]), (2, 2))
        self.assertEqual(r["exact_precision"], 2/6)
        self.assertEqual(r["exact_recall"], 2/5)
        self.assertEqual(r["exact_f1"], 4/11)
        self.assertEqual(r["state_accuracy"], .5)
        self.assertEqual(r["by_replicate"][0]["exact_changes"], 2)
        self.assertEqual(json.loads(json.dumps(r, allow_nan=False)), r)
        empty = transitions([[1], [0]], [[0], [1]])
        self.assertIsNone(empty["exact_f1"])
        self.assertEqual(sum(empty["timing"]["confusion"].values()), 0)

    def test_invalid_states_and_shapes(self):
        for states in ([1], [[-1]], [[True]], [[1.]], [[], []]):
            with self.assertRaises(ValueError):
                detection(states, [[True]])
        with self.assertRaises(ValueError):
            detection([[1]], [[1]])
        with self.assertRaises(ValueError):
            detection([[0, 1]], [[True]])
        with self.assertRaises(ValueError):
            transitions([[1]], [[True]])
        with self.assertRaises(ValueError):
            transitions([[1]], [[0, 1]])


class PairedRoutingTests(unittest.TestCase):
    def test_every_bootstrap_against_direct_resampling(self):
        rng = np.random.default_rng(95284)
        shape = (5, 16, 3)
        a, b, y = rng.integers(0, 4, size=(3, *shape))
        result = compare(a, b, y)
        for k, seed, name in ((1, 810211, "ci95_pp"), (2, 810212, "paired2_ci95_pp")):
            w = shape[1] // k
            draw = np.random.default_rng(seed).integers(w, size=(5, 10000, w))
            def correct(p):
                hits = (p == y).reshape(5, w, -1)
                return hits[np.arange(5)[:, None, None], draw].sum((0, 2, 3))
            expected = np.percentile(100 * (correct(a) - correct(b)) / y.size, [2.5, 97.5])
            np.testing.assert_array_equal(result[name], expected)
        ids = np.array(list(product(range(5), repeat=5)))
        net = (a[ids] == y[ids]).sum((1, 2, 3)) - (b[ids] == y[ids]).sum((1, 2, 3))
        np.testing.assert_array_equal(result["fits_ci95_pp"],
                                      np.percentile(100 * net / y.size, [2.5, 97.5]))
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)

    def test_paired_counts_and_negative_effects(self):
        a = np.array([[[0, 1, 1], [2, 1, 0]]], dtype=np.uint8)
        b = np.array([[[1, 0, 2], [2, 0, 0]]], dtype=np.uint8)
        r = compare(a, b, np.zeros_like(a))
        self.assertEqual(r["delta_pp"], -100/6)
        self.assertEqual(r["by_replicate_pp"], [-100/6])
        self.assertEqual((r["wins"], r["losses"], r["changed"], r["wrong_to_wrong"]), (1, 2, 4, 1))
        self.assertEqual(r["fits_ci95_pp"], [-100/6, -100/6])
        self.assertEqual(r["paired2_ci95_pp"], r["fits_ci95_pp"])

    def test_windows_pairs_and_fits_preserve_different_dependencies(self):
        y = np.zeros((2, 16, 2), dtype=int)
        a = y.copy()
        a[1] = 1
        r = compare(a, 1-a, y)
        self.assertEqual(r["ci95_pp"], [0., 0.])
        self.assertEqual(r["paired2_ci95_pp"], [0., 0.])
        # Linear percentiles on the four ordered draws [-100, 0, 0, 100].
        np.testing.assert_allclose(r["fits_ci95_pp"], [-92.5, 92.5])
        a[:] = 0
        a[:, ::2] = 1
        r = compare(a, 1-a, y)
        self.assertEqual(r["paired2_ci95_pp"], [0., 0.])
        self.assertLess(r["ci95_pp"][0], 0.)
        self.assertGreater(r["ci95_pp"][1], 0.)
        duplicates = compare(*(np.repeat(x, 4, axis=-1) for x in (a, 1-a, y)))
        for key in ("ci95_pp", "paired2_ci95_pp", "fits_ci95_pp"):
            self.assertEqual(duplicates[key], r[key])

    def test_invalid_comparisons(self):
        for shape in ((6, 16, 1), (2, 3, 5), (1, 0, 4), (2, 2)):
            x = np.zeros(shape, dtype=int)
            with self.assertRaises(ValueError):
                compare(x, x, x)
        y = np.ones((2, 2, 1), dtype=int)
        for a in (y.astype(float), -y, y.astype(bool), y[:1]):
            with self.assertRaises(ValueError):
                compare(a, y, y)


if __name__ == "__main__":
    unittest.main()
