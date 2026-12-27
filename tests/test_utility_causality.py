"""Group exclusion and purchased-information tests on synthetic windows only."""

import unittest
from unittest.mock import Mock, patch

import numpy as np
from sklearn.exceptions import NotFittedError

from gdm_estimators.structural import StructuralChannelSwitch
from gdm_estimators.utility import (
    BUDGETS, CostAwareRecovery, describe, history, paired_gains, probe_features, select_budget,
)


def historical():
    # Interleaved groups, deliberately unequal sizes. In-group rows are perfect
    # replicas, so holding out a row instead of a group would learn the wrong rule.
    groups = np.where(np.arange(72) % 3, 991, 7)
    large = groups == 991
    free = np.broadcast_to(large[:, None], (72, 10)).astype(float)
    paid = np.broadcast_to(large[:, None, None], (72, 4, 7)).astype(float)
    pred = np.broadcast_to(np.arange(3)[None, :, None], (72, 3, 4)).copy()
    y = np.broadcast_to((~large)[:, None], (72, 4)).astype(np.uint8)
    return free, paid, pred, y, groups


def channel_fixture():
    # Real probe inspection, with fixed calibration constants and recording
    # stand-ins for the two recovery models. No model is fitted to live scores.
    d = 8
    channel = StructuralChannelSwitch()
    channel.n_features_in_ = d
    channel.side_mass_ = np.zeros(d)
    channel.has_coupling_ = False
    channel.reference_rms_ = .7
    channel.inverse_ = np.eye(d)
    channel.full_ = Mock()
    channel.full_.transform.side_effect = lambda x: x + 1.
    channel.context_ = Mock()
    channel.context_.transform.side_effect = lambda x: x - 1.
    rng = np.random.default_rng(815911)
    payload = rng.normal(size=(4, d))
    known = rng.normal(size=(8, d))
    known -= known.mean(1, keepdims=True)
    known /= known.std(1, keepdims=True)
    observed = known + rng.normal(size=known.shape)
    return channel, payload, observed, known


def fixed_forecasts(budget, mode_scores=(.4, .4)):
    # Only the forest outputs are prescribed. Budget charging, callback,
    # construction of both feature sets and routing all run through recover.
    obj = CostAwareRecovery()
    obj.width_ = 4
    obj.value_ = Mock()
    gains = np.array([.8 if b == budget else -.2 for b in BUDGETS[1:]])
    obj.value_.predict.return_value = gains[None]
    obj.actions_ = [(Mock(), Mock()) for _ in BUDGETS]
    for pair in obj.actions_:
        for reg, score in zip(pair, mode_scores, strict=True):
            reg.predict.return_value = np.array([score])
    return obj


class CausalityTests(unittest.TestCase):
    def test_exact_group_exclusion_and_label_intervention(self):
        x, p, pred, y, groups = historical()
        large = groups == 991
        model = CostAwareRecovery(random_state=7).fit(x, p, pred, y, groups)
        altered = y.copy()
        altered[large] = 2
        after = CostAwareRecovery(random_state=7).fit(x, p, pred, altered, groups)
        self.assertEqual(model.oof_modes_.shape, (72, 5))
        # Training on the 24 outside windows always favours context.
        np.testing.assert_array_equal(model.oof_modes_[large], 1)
        np.testing.assert_array_equal(after.oof_modes_[large], model.oof_modes_[large])
        # Training on the 48 changed windows must see the intervention.
        np.testing.assert_array_equal(model.oof_modes_[~large], 0)
        np.testing.assert_array_equal(after.oof_modes_[~large], 2)
        np.testing.assert_array_equal(model.average_budget_gain_, 0.)
        np.testing.assert_array_equal(model.forecast_budgets(x[0]), 0.)

    def test_value_targets_use_realized_cross_fitted_choices(self):
        # Both groups contain 24 full and 24 context wins. Only the two-probe
        # features distinguish them. Every other representation ties.
        groups = np.repeat([3, 19], 48)
        labels = (np.arange(96) % 2).reshape(-1, 1)
        pred = np.broadcast_to(np.arange(3)[None, :, None], (96, 3, 1))
        free = np.zeros((96, 10))
        paid = np.zeros((96, 4, 7))
        paid[:, 1, 0] = labels.ravel()
        policy = CostAwareRecovery(random_state=202).fit(free, paid, pred, labels, groups)
        expected = np.zeros((96, 5))
        expected[:, 2] = labels.ravel()
        np.testing.assert_array_equal(policy.oof_modes_, expected)
        np.testing.assert_allclose(policy.average_budget_gain_, [0., 0., .5, 0., 0.])
        np.testing.assert_allclose(policy.forecast_budgets(free[0]), [0., 0., .5, 0., 0.])
        np.testing.assert_allclose(policy.average_action_gain_, [0., 0., -.5])

    def test_price_never_increases_demand_at_fixed_forecasts(self):
        rng = np.random.default_rng(80033)
        prices = np.r_[0., 1/16, .25, 1., 2., np.geomspace(.001, 100., 40)]
        prices.sort()
        for width in (1, 32, 40, 64):
            for values in rng.uniform(-1., 1., size=(20, 4)):
                g = np.r_[0., values]
                demand = [select_budget(g, width, p) for p in prices]
                self.assertTrue(np.all(np.diff(demand) <= 0))
                self.assertEqual(demand[-1], 0)
                for price, actual in zip(prices, demand, strict=True):
                    best = max(zip(BUDGETS, g), key=lambda t: (width*t[1]-price*t[0], -t[0]))
                    self.assertEqual(actual, best[0])

    def test_budget_and_action_tie_breaks(self):
        self.assertEqual(select_budget([0., .125, .25, .50, 1.], 8, 1.), 0)
        self.assertEqual(select_budget([0., .25, .375, .625, 1.], 8, 1.), 1)
        self.assertEqual(select_budget([0., .25, .5, .5, .5], 8, 0.), 2)
        for scores, mode, shift in (((0., 0.), "full", 1.), ((.25, .25), "context", -1.),
                                     ((-.5, .25), "raw", 0.)):
            c, x, _, _ = channel_fixture()
            request = Mock(side_effect=AssertionError("Unpaid callback"))
            with patch.object(c, "inspect", side_effect=AssertionError("Unpaid probe")):
                out, decision = fixed_forecasts(0, scores).recover(c, x, request, price=0.)
            request.assert_not_called()
            self.assertEqual((decision.probes, decision.mode), (0, mode))
            np.testing.assert_array_equal(out, x+shift)

    def test_exact_prefix_only_after_budget_and_only_one_request(self):
        for b in BUDGETS:
            c, x, px, pz = channel_fixture()
            model = fixed_forecasts(b)
            expected_free = describe(c, x)
            expected = expected_free if not b else np.r_[expected_free, probe_features(c, px[:b], pz[:b])]
            # Poison every unpaid observation. Do not supply even a backing view
            # of these values to the receiver.
            px[b:] = np.nan
            pz[b:] = np.inf
            trace = []
            value = model.value_.predict.return_value.copy()

            def value_step(features):
                trace.append("forecast")
                np.testing.assert_array_equal(features, expected_free[None])
                return value

            def request(amount):
                self.assertEqual(trace, ["forecast"])
                self.assertEqual(amount, b)
                trace.append("purchase")
                return px[:amount].copy(), pz[:amount].copy()

            model.value_.predict.side_effect = value_step
            with patch.object(c, "inspect", wraps=c.inspect) as inspect:
                out, decision = model.recover(c, x, request, price=.01)
            self.assertEqual(trace, ["forecast", "purchase"] if b else ["forecast"])
            self.assertEqual(inspect.call_count, int(b != 0))
            if b:
                seen_x, seen_z = inspect.call_args.args
                np.testing.assert_array_equal(seen_x, px[:b])
                np.testing.assert_array_equal(seen_z, pz[:b])
            self.assertEqual((decision.probes, decision.mode), (b, "context"))
            np.testing.assert_array_equal(out, x-1.)
            c.full_.transform.assert_not_called()
            for j, pair in zip(BUDGETS, model.actions_, strict=True):
                for reg in pair:
                    if j == b:
                        reg.predict.assert_called_once()
                        np.testing.assert_array_equal(reg.predict.call_args.args[0], expected[None])
                    else:
                        reg.predict.assert_not_called()

    def test_price_cancels_purchase_before_any_probe_access(self):
        c, x, _, _ = channel_fixture()
        model = fixed_forecasts(8)
        request = Mock(side_effect=AssertionError("Probe price exceeds benefit"))
        _, decision = model.recover(c, x, request, price=1.)
        self.assertEqual(decision.probes, 0)
        request.assert_not_called()
        with self.assertRaises(ValueError):
            model.forecast_actions(describe(c, x), 0, np.zeros(7))
        with self.assertRaises(ValueError):
            model.forecast_actions(describe(c, x), 1)

    def test_archived_features_are_prefix_specific_and_local_to_the_window(self):
        c, x, px, pz = channel_fixture()
        c.full_.predict.side_effect = lambda a: a.argmax(1)
        c.context_.predict.side_effect = lambda a: a.argmin(1)
        blocks = np.stack((x, -x))
        observed, known = np.stack((px, -px)), np.stack((pz, -pz))
        base, paid, pred = history(c, blocks, observed, known)
        for n_kept, budget in enumerate((1, 2, 4), start=1):
            modified = observed.copy()
            modified[0, budget:] += 100.
            f, p, a = history(c, blocks, modified, known)
            np.testing.assert_array_equal(f, base)
            np.testing.assert_array_equal(a, pred)
            np.testing.assert_array_equal(p[0, :n_kept], paid[0, :n_kept])
            np.testing.assert_array_equal(p[1], paid[1])
            self.assertFalse(np.array_equal(p[0, -1], paid[0, -1]))

    def test_reject_wrong_probe_prefix_or_invalid_purchase(self):
        c, x, px, pz = channel_fixture()
        model = fixed_forecasts(2)
        for result in (None, (), (px,pz,px), (px,pz)):
            with patch("gdm_estimators.utility._pair",side_effect=AssertionError("Unpaid rows")):
                with self.assertRaises(ValueError):
                    model.recover(c, x, lambda _:result, price=0.)
        for size in (0, 1, 3, 8):
            callback = Mock(return_value=(px[:size], pz[:size]))
            with self.assertRaises(ValueError):
                model.recover(c, x, callback, price=0.)
            callback.assert_called_once_with(2)
        for observed, known in ((px[:2], pz[:1]), (px[:2], 2*pz[:2]), (px[:2, :-1], pz[:2, :-1])):
            with self.assertRaises(ValueError):
                model.recover(c, x, lambda _: (observed, known), price=0.)
        with self.assertRaises(ValueError):
            model.recover(c, x, price=0.)
        never = Mock(side_effect=AssertionError("Invalid input bought a probe"))
        with self.assertRaises(ValueError):
            model.recover(c, x[:-1], never, price=0.)
        for price in (-1., True, np.inf, np.nan, "1"):
            with self.assertRaises(ValueError):
                model.recover(c, x, never, price=price)
        never.assert_not_called()

    def test_invalid_training_groups_and_unfitted_prediction(self):
        x, p, pred, y, groups = historical()
        almost = groups.copy()
        almost[0] = 991  # only 23 rows outside the larger group
        for bad in (groups[:-1], groups.astype(float), groups[:, None], np.zeros_like(groups), almost):
            with self.assertRaises(ValueError):
                CostAwareRecovery().fit(x, p, pred, y, bad)
        with self.assertRaises(NotFittedError):
            CostAwareRecovery().forecast_budgets(x[0])
        with self.assertRaises(ValueError):
            paired_gains(pred, y.astype(float))


if __name__ == "__main__":
    unittest.main()
