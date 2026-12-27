"""Synthetic archive checks, independent of the fitted models."""
import unittest

import numpy as np

from utility_study.routing import NAMES, routes


def fixture(n=64, coupled=True):
    paid = np.zeros((16, 4, 7))
    paid[:, :, 0] = .6
    paid[:, :, 1] = np.log(1.01)
    return dict(pred=np.zeros((16, 3, n), int), values=np.zeros((16, 5)),
                gains=np.zeros((16, 5, 3)), average=np.zeros(5), paid=paid,
                coupled=np.array([coupled]), rms=np.ones((16, 4)),
                mae=np.zeros((16, 2, 3)), hits=np.zeros((16, 2, 3), np.uint8))


class RoutingTest(unittest.TestCase):
    def test_all_policies_against_scalar_choices(self):
        rng = np.random.default_rng(591)
        budgets = (0, 1, 2, 4, 8)
        for n in (32, 64):
            d = fixture(n)
            for key in ("gains", "values", "average"):
                a = d[key][..., 1:]
                a[:] = rng.integers(-5, 12, size=a.shape) / 64
            d["mae"][:] = rng.integers(0, 6, size=(16, 2, 3))
            for j, b in enumerate((1, 8)):
                d["hits"][:, j] = rng.integers(0, b+1, size=(16, 3))
            out = routes(d)
            self.assertEqual(len(set(NAMES)), 24)
            self.assertEqual(set(out), {k + name for name in NAMES for k in ("cost/", "mode/")})
            for col in out.values():
                self.assertEqual(col.dtype, np.uint8)
                self.assertEqual(col.shape, (16,))

            for w in range(16):
                def check(name, mode, cost):
                    self.assertEqual(out["mode/" + name][w], mode, name)
                    self.assertEqual(out["cost/" + name][w], cost, name)

                for j, name in enumerate(("full", "context", "raw")):
                    check(name, j, 0)
                for j, b in enumerate((1, 8)):
                    h, m = d["hits"][w, j], d["mae"][w, j]
                    check(f"v2_{b}", 0, b)
                    check(f"mae_{b}", min(range(3), key=lambda k: m[k]), b)
                    check(f"teacher_{b}", max(range(3), key=lambda k: (h[k], -m[k])), b)
                modes = [max(range(3), key=lambda a: row[a]) for row in d["gains"][w]]
                for j, b in enumerate(budgets):
                    check(f"b{b}", modes[j], b)
                for name, v in (("active", d["values"][w]), ("global", d["average"])):
                    previous = 8
                    for i, price in enumerate((0., 1/16, .25, 1., 2.)):
                        j = max(range(5), key=lambda k: n*v[k] - price*budgets[k])
                        check(f"{name}{i}", modes[j], budgets[j])
                        self.assertLessEqual(budgets[j], previous)
                        previous = budgets[j]

    def test_teacher_uses_hits_then_mae_then_action_order(self):
        d = fixture()
        d["hits"][:, 0] = [0, 1, 1]
        d["mae"][:, 0] = [0., .3, .2]
        d["hits"][:, 1] = [5, 5, 5]
        d["mae"][:, 1] = [.4, .1, .1]
        d["gains"][:, 1] = [0., .1, .1]
        d["gains"][:, 2] = [0., -.1, 0.]
        out = routes(d)
        for k, expected in (("teacher_1", 2), ("teacher_8", 1), ("mae_1", 0),
                            ("mae_8", 1), ("b1", 1), ("b2", 0)):
            np.testing.assert_array_equal(out["mode/" + k], expected)

    def test_structural_thresholds(self):
        for coupled in (True, False):
            d = fixture(coupled=coupled)
            p = d["paid"][:5, 0]
            d["rms"][:5, 0] = [.01, .12, .12, .1, .7]
            p[:, 1] = np.log(.01 + d["rms"][:5, 0])
            if coupled:
                p[:, 0] = [.5, .4, 0., -.1, -2.]
                p[:, 5] = [0, 1, 1, 1, 1]
            else:
                p[:, 2] = np.log([.25, 4., .2, .15, 5.])
                p[:, 5] = [0, 0, 1, 1, 1]
            p[:, 6] = [0, 0, 1, 0, 1]
            out = routes(d)
            np.testing.assert_array_equal(out["mode/v2_1"][:5], [0, 0, 1, 2, 1])
            np.testing.assert_array_equal(out["mode/v2_8"], 0)

    def test_budget_ties_and_window_length(self):
        for n, b in ((32, 0), (64, 1)):
            d = fixture(n)
            d["values"][:, 1] = .02
            d["average"][:] = np.array([0, 0, 4, 6, 10]) / n
            out = routes(d)
            np.testing.assert_array_equal(out["cost/active3"], b)
            np.testing.assert_array_equal(out["cost/global3"], 2)
            np.testing.assert_array_equal(out["cost/global4"], 0)

    def test_no_access_to_extra_fields_or_dependence_on_unused_predictions(self):
        class Inputs(dict):
            def __getitem__(self, key):
                if key not in self:
                    raise AssertionError(key)
                return super().__getitem__(key)

        d = Inputs(fixture())
        d["values"][:, 1] = .1
        out = routes(d)
        d["pred"][:] = 15
        d["gains"][:, [0, 2, 3, 4], 2] = 1.
        changed = routes(d)
        for k in out:
            if "/active" in k:
                np.testing.assert_array_equal(out[k], changed[k])
        np.testing.assert_array_equal(changed["mode/b8"], 2)

    def test_corrupt_inputs(self):
        for k in fixture():
            with self.subTest(missing=k):
                d = fixture()
                del d[k]
                with self.assertRaises(ValueError):
                    routes(d)
        for k, bad in (("pred", np.zeros((16, 3, 31), int)),
                       ("pred", -np.ones((16, 3, 64), int)),
                       ("pred", np.zeros((16, 3, 64))),
                       ("coupled", [1]), ("average", [1., 0, 0, 0, 0]),
                       ("values", np.full((16, 5), np.inf)),
                       ("hits", np.ones((16, 2, 3))),
                       ("hits", np.full((16, 2, 3), 2)),
                       ("mae", -np.ones((16, 2, 3))),
                       ("rms", np.zeros((16, 4)))):
            with self.subTest(array=k), self.assertRaises(ValueError):
                routes({**fixture(), k: bad})
        for key, index, value in (("paid", (5, 2, 5), 1.), ("paid", (3, 3, 6), 1.),
                                  ("paid", (1, 1, 0), -3.), ("paid", (0, 1, 2), np.nan),
                                  ("gains", (4, 1, 0), .1), ("gains", (4, 1, 2), 1.2)):
            d = fixture()
            d[key][index] = value
            with self.subTest(index=index), self.assertRaises(ValueError):
                routes(d)
