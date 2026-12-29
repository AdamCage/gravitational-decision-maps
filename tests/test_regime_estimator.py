"""Synthetic tests only. Never fetch study sources or open held-out targets."""
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from threadpoolctl import threadpool_limits

from gdm_estimators import adaptive as ar, regime as rg
from regime_study import channels as ch


eq = np.testing.assert_array_equal
close = np.testing.assert_allclose


class TestRiskRouter(unittest.TestCase):
    def setUp(self):
        self.phi = np.array([[[0.], [0.]], [[.5], [.5]]])
        self.y = np.array([[1, 0], [1, 0]])
        # Mode 0 gains [0, +1, +.5]. Mode 1 gains [0, -.5, +.5].
        self.pred = np.array([[[0, 1, 1], [1, 0, 1]],
                              [[1, 0, 1], [1, 1, 0]]])

    def test_exact_paired_gains_and_worst_case(self):
        m = rg.WindowRiskRouter(radius=.25, padding=.125, max_distance=.5)
        m.fit(self.phi, self.pred, self.y)
        eq(m.gains_, [[0, 1, .5], [0, -.5, .5]])
        x = np.array([[.25], [0.], [0.]])
        a = m.route(x)
        eq(a.compatible, [[1, 0], [1, 1], [1, 1]])
        eq(a.action, [1, 2, 2])
        eq(a.lower_gain, [[0, .875, .375], [0, -.625, .375], [0, -.625, .375]])
        for i in range(len(x)):
            ref = m.route_history(np.delete(x, i, 0))
            eq(a.distance[i], ref.distance[0])
            eq(a.action[i], ref.action[0])

    def test_default_singleton_far_input_and_ties(self):
        m = rg.WindowRiskRouter(radius=0., max_distance=.25, padding=.5)
        m.fit(self.phi, self.pred, self.y)
        self.assertEqual(m.route([[0.]]).action.item(), 0)
        far = m.route([[1.], [1.]])
        eq(far.action, [0, 0])
        self.assertFalse(far.compatible.any())
        tie = m.route_history([[.25]])
        eq(tie.compatible, [[1, 1]])
        eq(tie.action, [0])
        m = rg.WindowRiskRouter(padding=0.).fit(self.phi, np.zeros_like(self.pred), self.y)
        eq(m.route([[0.], [.5]]).action, [0, 0])

    def test_invalid_fractions_shapes_targets_and_features(self):
        for kw in (dict(radius=-1), dict(padding=np.nan), dict(max_distance=1.1)):
            with self.assertRaises(ValueError):
                rg.WindowRiskRouter(**kw).fit(self.phi, self.pred, self.y)
        for p, q, y in ((self.phi + 1, self.pred, self.y),
                        (self.phi, self.pred[:1], self.y),
                        (self.phi, self.pred[:, :, :1], self.y),
                        (self.phi, self.pred, self.y.astype(float)),
                        (self.phi, self.pred-1, self.y)):
            with self.assertRaises(ValueError):
                rg.WindowRiskRouter().fit(p, q, y)
        with self.assertRaises(NotFittedError):
            rg.WindowRiskRouter().route([[1.]])
        m = rg.WindowRiskRouter().fit(self.phi, self.pred, self.y)
        for x in ([], [[2.]], [[-1.]], [[np.inf]], [[1., 1.]]):
            for f in (m.route, m.route_history):
                with self.assertRaises(ValueError):
                    f(x)


class TestTransforms(unittest.TestCase):
    def test_rotation_and_remix(self):
        rng = np.random.default_rng(4113)
        z, e = rng.normal(size=(2, 83, 9))
        inv = np.eye(9)*.8
        x = z+e
        original, dec, shuffled, dense, half, small = rg._remix(x, z, inv, 47)
        eq(original, x)
        close(dec, z+e@inv, atol=1e-14)
        close(np.sort(shuffled-z, axis=1), np.sort(e, axis=1), atol=1e-14)
        close((dense-z).T@(dense-z), e.T@e, atol=1e-12)
        close(half-z, (e+dense-z)/np.sqrt(2.), atol=1e-14)
        close(small, z+.25*e, atol=1e-14)
        eq(rg._remix(x, z, inv, 47)[3], dense)

    def test_portable_argmax_new_ties_and_dtype_limit(self):
        x = np.array([[1., 1.+1e-8, .25], [-1., -1.+1e-8, -2.],
                      [65503.9, 65504., 65503.91], [1., 1., 0.], [0., 1e-13, -1.]])
        before = x.copy()
        for dtype in (np.float16, np.float32, np.float64):
            result = rg._portable(x, dtype)
            self.assertEqual(result.dtype, dtype)
            eq(result.argmax(1), x.argmax(1))
            self.assertTrue(np.isfinite(result).all())
            good = x.astype(dtype).argmax(1) == x.argmax(1)
            eq(result[good], x.astype(dtype)[good])
        eq(x, before)
        with self.assertRaises(ValueError):
            rg._portable(x, int)
        with self.assertRaises(ValueError):
            rg._portable(x*2., np.float16)

    def test_signature_degenerate_rows(self):
        x = np.zeros((3, 10))
        x[0, 3] = 1e10
        x[2] = .125
        phi = rg._signature(x, np.eye(x.shape[1]))
        self.assertEqual(phi.shape, (3, 24))
        self.assertTrue(np.isfinite(phi).all() and phi.min() >= 0 and phi.max() <= 1)


class TestRegimeEstimator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(4113)
        z = rng.normal(size=(704, 14))
        z = (z-z.mean(1, keepdims=True))/z.std(1, keepdims=True)
        x, cls.modes = ch.simulate(z[:640], z[640:], 1147)
        cls.x, cls.z = x, z[:640]
        cls.fits = []
        original = ar.AdaptiveScoreRepair.fit
        def capture(obj, X, y, *, validation):
            cls.fits.append((X.copy(), y.copy(), validation[1].copy()))
            return original(obj, X, y, validation=validation)
        with threadpool_limits(limits=1), patch.object(ar.AdaptiveScoreRepair, "fit", capture), \
                patch.object(rg, "_remix", wraps=rg._remix) as calls:
            cls.m = rg.RegimeScoreRepair(random_state=541).fit(
                x[:512], z[:512], validation=(x[512:], z[512:640]))
            cls.remixes = [c.args for c in calls.call_args_list]

    def test_copies_stay_together_no_validation_in_experts(self):
        for x, z, zv in self.fits[:2]:
            eq(x, self.x[:408])
            eq(z, self.z[:408])
            eq(zv, self.z[408:512])
        _, z, zv = self.fits[2]
        eq(z, np.repeat(self.z[:408], 6, axis=0))
        eq(zv, np.repeat(self.z[408:512], 6, axis=0))
        # The four folds never exchange residuals in rotations or matrix fitting.
        self.assertEqual(len(self.remixes), 6)
        for i, fold in enumerate(np.split(np.arange(408), 4)):
            x0, z0, inv, _ = self.remixes[i]
            eq(x0, self.x[fold])
            eq(z0, self.z[fold])
            close(inv @ ar._response(x0-z0), np.eye(14), atol=1e-12)
            eq(np.split(z, 4)[i], np.repeat(z0, 6, axis=0))
        eq(self.remixes[4][1], self.z[408:512])
        eq(self.remixes[5][1], self.z[512:])
        self.assertEqual(self.m.router_.n_calibration_, 128)
        self.assertEqual(self.m.router_.gains_.shape, (6, len(self.m.names)))

    def test_loo_feature_exclusion_and_order(self):
        for q in self.modes.values():
            ref = self.m.route(q)
            for i in (0, 1, 18, 62, 63):
                x = q.copy()
                x[i] = np.arange(14)*1e5
                changed = self.m.route(x)
                eq(ref.distance[i], changed.distance[i])
                eq(ref.action[i], changed.action[i])
            eq(self.m.route(q[::-1]).action[::-1], ref.action)

    def test_actions_portable_scores_and_predict(self):
        for q in self.modes.values():
            pred = self.m.decisions(q)
            route = self.m.route(q)
            expected = pred[np.arange(len(q)), route.action]
            eq(self.m.predict(q), expected)
            eq(self.m.predict(q[::-1])[::-1], expected)
            for dtype in (np.float32, np.float16):
                scores, actual = self.m.restore(q, output_dtype=dtype)
                eq(actual.action, route.action)
                eq(scores.argmax(1), expected)
                self.assertEqual(scores.dtype, dtype)
        clean = self.modes["clean"]
        eq(self.m.restore(clean)[0], clean)
        q = self.modes["impulse"][:1]
        eq(self.m.restore(q)[0], q)

    def test_dictionary_parity_and_linear_rule(self):
        ctx = ar._context(self.x[:408], self.z[:408])
        eq(rg.DictionaryExpert(steps=3)._features(self.x, ctx), ar._evidence(self.x, ctx))
        with self.assertRaises(ValueError):
            rg.DictionaryExpert(steps=True)._features(self.x, ctx)
        linear = self.m.experts_[self.m.names.index("linear")-1]
        with self.assertRaises(ValueError):
            rg.LinearExpert().fit(self.x[:1], self.z[:1])
        close(linear.center_, self.z[:408].mean(0))
        eq(linear.transform(self.modes["clean"]), self.modes["clean"])
        q = self.modes["dense"]
        eq(linear.transform(q).argmax(1), linear.predict(q))

    def test_input_rejection_clone_and_accounting(self):
        self.assertGreater(self.m.parameter_bytes_, 0)
        unfitted = clone(self.m)
        with self.assertRaises(NotFittedError):
            unfitted.predict(self.x)
        for q in (self.x[:, :2], self.x[:, :-1], self.x[:0], self.x * np.nan):
            with self.assertRaises(ValueError):
                self.m.predict(q)
        for n, val in ((63, 16), (64, 15)):
            with self.assertRaises(ValueError):
                unfitted.fit(self.x[:n], self.z[:n], validation=(self.x[-val:], self.z[-val:]))
        with self.assertRaises(ValueError):
            unfitted.fit(self.x[:80], self.z[:80]+1., validation=(self.x[-20:], self.z[-20:]))


if __name__ == "__main__":
    unittest.main()
