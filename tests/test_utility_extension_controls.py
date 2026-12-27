"""Synthetic archives only. No reading of development or evaluation files."""

import json
import pickle
import unittest
from unittest.mock import patch

import numpy as np

from utility_study import extension_controls as ec


def synthetic():
    x = np.zeros((5, 128, 10))
    x[:, ::2, 9] = -1.
    x[:, 1::2, 9] = 3.
    y = np.zeros((5, 128, 64), dtype=np.uint8)
    pred = np.ones((5, 128, 3, 64), dtype=np.uint8)
    pred[:, :, 0, :32] = 0
    pred[:, ::2, 1, :] = 0
    pred[:, 1::2, 2, :] = 0
    # Intentionally omit all other fields. No paid feedback is available here.
    return dict(free=x, labels=y, pred=pred)


def fit_synthetic(archive):
    with patch.object(ec.old, "read", return_value=(archive, [])) as read:
        result = ec.fit()
        read.assert_called_once_with(ec.t.TRAIN, "k49_sim")
    return result


class ExtensionControlTests(unittest.TestCase):
    def test_api_pickling_and_row_independence(self):
        data = synthetic()
        for item in data.values():
            item.flags.writeable = False
        model = fit_synthetic(data)
        clone = pickle.loads(pickle.dumps(model, protocol=5))
        x = data["free"][0, :16]
        result = ec.predict(model, x)
        reversed_result = ec.predict(clone, x[::-1])
        self.assertEqual(list(result), ["ridge", "direct", "stump"])
        for name, modes in result.items():
            self.assertEqual(modes.shape, (16,))
            self.assertEqual(modes.dtype, np.uint8)
            np.testing.assert_array_equal(modes, np.tile([1, 2], 8))
            np.testing.assert_array_equal(modes, reversed_result[name][::-1])
        rule = ec.stump(model)
        self.assertEqual(rule, dict(feature=9, threshold=1., left=1, right=2,
                                    left_rows=320, right_rows=320, sum_gain=320.))
        self.assertEqual(json.loads(json.dumps(rule, allow_nan=False)), rule)
        threshold = np.zeros((16, 10))
        threshold[:, 9] = 1.
        np.testing.assert_array_equal(ec.predict(model, threshold)["stump"], 1)

    def test_majority_winner_differs_from_maximum_gain(self):
        data = synthetic()
        data["free"].fill(0.)
        pred = data["pred"]
        pred.fill(1)
        pred[:, :80, 1, 0] = 0      # Context wins most windows by one correct answer.
        pred[:, 80:, 2, :] = 0      # Raw wins fewer windows but by 64 answers.
        model = fit_synthetic(data)
        results = ec.predict(model, np.zeros((16, 10)))
        np.testing.assert_array_equal(results["direct"], 1)
        np.testing.assert_array_equal(results["ridge"], 2)
        np.testing.assert_array_equal(results["stump"], 2)
        self.assertEqual(ec.stump(model), dict(feature=None, threshold=None, left=2, right=2,
                                               left_rows=640, right_rows=0, sum_gain=240.))

    def test_equal_actions_keep_constant_full(self):
        data = synthetic()
        data["pred"].fill(0)
        model = fit_synthetic(data)
        self.assertIsNone(ec.stump(model)["feature"])
        for pred in ec.predict(model, data["free"][0, :16]).values():
            np.testing.assert_array_equal(pred, 0)

    def test_tied_splits_and_minimum_leaf(self):
        x = np.zeros((36, 10))
        x[:, 2] = x[:, 8] = np.repeat([0., 1., 2.], 12)
        g = np.zeros((36, 3))
        g[:12, 1] = 1.
        g[-12:, 2] = 1.
        split = ec._best_split(x, g)
        self.assertEqual((split.feature, split.threshold, split.left, split.right), (2, .5, 1, 2))
        keep = np.r_[0:12, 24:36]
        self.assertEqual(ec._best_split(x[keep], g[keep]).left_rows, 12)
        self.assertIsNone(ec._best_split(x[keep[1:]], g[keep[1:]]).feature)
        x[11, 2] = x[11, 8] = 2.
        self.assertIsNone(ec._best_split(x[keep], g[keep]).feature)

    def test_adjacent_floats_do_not_move_a_training_row_across_the_cut(self):
        low = np.nextafter(1., np.inf)
        high = np.nextafter(low, np.inf)
        x = np.zeros((24, 10))
        x[:, 0] = np.repeat([low, high], 12)
        g = np.zeros((24, 3))
        g[:12, 1] = 1.
        g[12:, 2] = 1.
        split = ec._best_split(x, g)
        self.assertTrue(low <= split.threshold < high)
        np.testing.assert_array_equal(split.predict(x), np.repeat([1, 2], 12))

    def test_against_exhaustive_search_of_every_pair_of_leaf_actions(self):
        rng = np.random.default_rng(55031)
        for _ in range(3):
            x = rng.integers(-3, 6, (96, 10)).astype(float)
            g = rng.integers(-64, 65, (96, 3))/64.
            g[:, 0] = 0.
            split = ec._best_split(x, g)
            total = g.sum(0)
            a = int(total.argmax())
            best = (float(total[a]), None, None, a, a)
            for column in range(10):
                values = np.unique(x[:, column])
                for threshold in (values[:-1]+values[1:])/2:
                    left = x[:, column] <= threshold
                    if min(left.sum(), (~left).sum()) < 12:
                        continue
                    for i in range(3):
                        for j in range(3):
                            gain = g[left, i].sum()+g[~left, j].sum()
                            if gain > best[0]:
                                best = (gain, column, threshold, i, j)
            self.assertEqual((split.sum_gain, split.feature, split.threshold, split.left, split.right), best)

    def test_reject_bad_arrays(self):
        model = fit_synthetic(synthetic())
        for bad in (np.zeros((15, 10)), np.zeros((16, 11)), np.full((16, 10), np.nan),
                    np.zeros((16, 10), dtype=bool)):
            with self.assertRaises(ValueError):
                ec.predict(model, bad)
        for key in ("free", "labels", "pred"):
            data = synthetic()
            data[key] = data[key][..., :-1]
            with self.assertRaises(ValueError):
                fit_synthetic(data)


if __name__ == "__main__":
    unittest.main()
