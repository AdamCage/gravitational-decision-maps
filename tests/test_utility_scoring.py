"""Post-lock score checks on small artificial panels with hand-computable outcomes."""

import json
import unittest

import numpy as np

from utility_study.scoring import score


def panel():
    y = np.tile([0, 0, 0, 9], (5, 16, 1)).astype(np.uint8)
    states = np.tile([0, 4], (5, 8)).astype(np.uint8)
    even = states == 0
    pred = np.zeros((5, 16, 3, 4), dtype=np.uint8)
    pred[:, :, 1] = [0, 9, 9, 9]
    pred[:, ::2, 2] = y[:, ::2]
    pred[:, 1::2, 2] = 1
    data = dict(pred=pred, states=states, values=np.zeros((5, 16, 5)),
                gains=np.zeros((5, 16, 5, 3)), mean_gain=np.zeros((5, 16, 3)))
    # Only the two-probe option has positive incremental value in even windows.
    data["values"][:, ::2, 2] = .625
    data["gains"][:, :, :, 1:] = [-.125, -.625]
    data["gains"][:, ::2, 2, 1:] = [-.25, .25]

    def register(name, action, probes):
        data["mode/"+name] = np.broadcast_to(action, (5, 16)).astype(np.uint8)
        data["cost/"+name] = np.broadcast_to(probes, (5, 16)).astype(np.uint8)

    for i, method in enumerate(("full", "context", "raw")):
        register(method, i, 0)
    for n in (1, 8):
        register("v2_"+str(n), 1, n)
        register("teacher_"+str(n), 0, n)
        register("mae_"+str(n), 2, n)
    for n in (0, 1, 2, 4, 8):
        register("b"+str(n), 2*even if n == 2 else 0, n)
    for i in range(5):
        register("active"+str(i), 2*even if i < 4 else 0, 2*even if i < 4 else 0)
        register("global"+str(i), 2*even if i < 3 else 0, 2 if i < 3 else 0)
    return data, y


class UtilityScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data, y = panel()
        for a in (*data.values(), y):
            a.setflags(write=False)
        cls.report = score(data, y)

    def test_summary_unbalanced_classes_and_json(self):
        r = self.report
        self.assertEqual((r["frames"], r["windows"], r["payload"], r["classes_present"]),
                         (320, 80, 4, 2))
        self.assertEqual(len(r["summary"]), 24)
        self.assertEqual(r["summary"]["active3"], dict(
            correct=280, probes=80, accuracy=.875, throughput=.70, balanced_accuracy=.75,
            modes=[40, 0, 40], budgets=[40, 0, 40, 0, 0],
        ))
        self.assertEqual(r["summary"]["full"]["balanced_accuracy"], .5)
        self.assertAlmostEqual(r["summary"]["context"]["balanced_accuracy"], 2/3)
        self.assertEqual(json.loads(json.dumps(r, allow_nan=False)), r)

    def test_primary_contrast_and_repricing(self):
        r = self.report
        self.assertEqual(set(r["contrasts"]), set(r["summary"])-{"active3"})
        c = r["contrasts"]["full"]
        self.assertEqual((c["delta_pp"], c["utility_pp"]), (12.5, -12.5))
        self.assertAlmostEqual(c["throughput_pp"], -5.)
        self.assertEqual((c["wins"], c["losses"], c["changed"]), (40, 0, 40))
        prices = r["prices"]
        self.assertEqual([p["price"] for p in prices], [0., .0625, .25, 1., 2.])
        for i, p in enumerate(prices):
            self.assertEqual(set(p["contrasts"]), {"full", "context", "raw", "b0", f"global{i}", "active0"})
            self.assertEqual(p["utility"], 87.5-25*p["price"] if i < 4 else 75.)
            self.assertEqual(p["contrasts"]["b0"]["utility_pp"], p["utility"]-75.)
        self.assertEqual(prices[4]["contrasts"]["active0"]["utility_pp"], 37.5)
        self.assertEqual(prices[3]["contrasts"]["global3"], r["contrasts"]["global3"])

    def test_active_budget_forecasts_and_purchase_bias(self):
        diagnostics = self.report["diagnostics"]
        self.assertEqual(diagnostics, self.report["prices"][3]["diagnostics"])
        self.assertEqual(diagnostics["action_mse"]["context"], dict(mse=.125**2/2, constant_mse=.25**2))
        self.assertEqual(diagnostics["action_mse"]["raw"], dict(mse=.125**2/2, constant_mse=.3125))
        self.assertEqual(diagnostics["purchase"]["all"], dict(
            windows=80, predicted_pp=31.25, realized_pp=12.5, bias_pp=18.75))
        self.assertEqual(diagnostics["purchase"]["paid"], dict(
            windows=40, predicted_pp=62.5, realized_pp=25., bias_pp=37.5))
        self.assertEqual(self.report["prices"][4]["diagnostics"]["purchase"]["paid"],
                         dict(windows=0, predicted_pp=None, realized_pp=None, bias_pp=None))

    def test_prediction_error_uses_archived_mean_and_b0_not_full(self):
        data, y = panel()
        # The free policy now uses context everywhere. This deliberately changes
        # the incremental target while preserving the full action's answers.
        data["mode/b0"][:] = 1
        data["mean_gain"][:, :, 1] = -.25
        data["mean_gain"][:, :, 2] = -.25
        r = score(data, y)
        diagnostics = r["diagnostics"]
        self.assertEqual(diagnostics["action_mse"]["context"]["constant_mse"], 0.)
        self.assertEqual(diagnostics["action_mse"]["raw"]["constant_mse"], .25)
        self.assertEqual(diagnostics["purchase"]["paid"]["realized_pp"], 50.)
        self.assertEqual(diagnostics["purchase"]["paid"]["bias_pp"], 12.5)

    def test_state_outputs_and_matched_budgets(self):
        groups = self.report["by_state"]
        self.assertEqual(set(groups), {"0", "4"})
        self.assertEqual(groups["0"]["accuracy"]["active3"], 1.)
        self.assertEqual(groups["0"]["utility"]["active3"], 50.)
        self.assertEqual(groups["4"]["utility"]["active3"], 75.)
        self.assertEqual(groups["4"]["diagnostics"]["purchase"]["paid"]["windows"], 0)
        self.assertEqual(groups["4"]["modes"], [40, 0, 0])
        self.assertEqual(groups["0"]["budgets"], [0, 0, 40, 0, 0])
        for b in ("1", "8"):
            matched = self.report["equal_budget"][b]
            self.assertEqual(matched["v2_"+b]["delta_pp"], 25.)
            self.assertEqual(matched["teacher_"+b]["delta_pp"], 0.)
            for c in matched.values():
                self.assertEqual(c["utility_pp"], c["delta_pp"])
                self.assertEqual(c["ci95_pp"], c["accuracy_ci95_pp"])

    def test_hindsight_oracle_is_one_action_per_window(self):
        data, y = panel()
        y[:] = [0, 1, 0, 1]
        data["pred"][:, :, 0] = 0
        data["pred"][:, :, 1] = 1
        data["pred"][:, :, 2] = 2
        data["states"][:] = 7
        r = score(data, y)
        self.assertEqual(r["oracle"], dict(correct=160, accuracy=.5, utility_pp=50., modes=[80, 0, 0]))
        self.assertEqual(list(r["by_state"]), ["7"])

    def test_reject_invalid_shapes_values_and_costs(self):
        for name, value in (("cost/b2", 4), ("cost/active2", 3), ("mode/active0", 3),
                            ("mode/full", 2), ("values", np.inf), ("gains", np.nan), ("mean_gain", 3.)):
            data, y = panel()
            data[name].flat[0] = value
            with self.subTest(name=name), self.assertRaises(ValueError):
                score(data, y)
        for key in ("pred", "states", "mean_gain", "values", "gains", "mode/b1"):
            data, y = panel()
            data[key] = data[key][:4]
            with self.subTest(key=key), self.assertRaises(ValueError):
                score(data, y)
        data, y = panel()
        for bad in (y[:, :15], y[:, :, :0], y.astype(bool), y.astype(float), -np.ones(y.shape, int)):
            with self.assertRaises(ValueError):
                score(data, bad)


if __name__ == "__main__":
    unittest.main()
