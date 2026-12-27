"""Offline tests using artificial standardized scores and known additive faults."""

import json
import pickle
import unittest
from unittest.mock import patch
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning

from drift_study import controls as c
from gdm_estimators.adaptive import _response


def fixture(d, n=1536, seed=441117):
    rng = np.random.default_rng(seed+d)
    z = rng.normal(size=(n, d))
    z[np.arange(n), rng.integers(0, d, n)] += 4.5
    z -= z.mean(1, keepdims=True)
    z /= z.std(1, keepdims=True)
    b = np.eye(d)+np.roll(np.diag(rng.uniform(.15, .43, d)), 1, axis=1)
    indices = np.argsort(rng.random((n, d)), axis=1)[:, :4]
    amplitudes = rng.uniform(1, 8, indices.shape)*rng.choice([-1., 1.], size=indices.shape)
    x = z+np.einsum("ni,nij->nj", amplitudes, b[indices])
    return x.astype(np.float16).astype(np.float64), z


class ControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        x, z = fixture(101)
        cls.x, cls.z = x, z
        cls.bank = _response(x[:1024]-z[:1024])
        cls.models = c.fit_controls(x[:1024], z[:1024], x[1024:1280], z[1024:1280], cls.bank, 12)

    def test_api_scores_selection_and_budget(self):
        q, truth = self.x[1024:1280], self.z[1024:1280]
        self.assertEqual(list(self.models), ["sparse", "neural"])
        for name, model in self.models.items():
            with self.subTest(name=name):
                info = model.info
                json.dumps(info, allow_nan=False)
                self.assertEqual(info["bytes"], len(pickle.dumps(model, protocol=5)))
                self.assertLessEqual(info["bytes"], 2*1024**2)
                out = model.transform(q)
                self.assertEqual(out.shape, truth.shape)
                self.assertTrue(np.isfinite(out).all())
                self.assertEqual(info["hits"], int(np.sum(out.argmax(1) == truth.argmax(1))))
                self.assertAlmostEqual(info["mse"], float(np.mean((out-truth)**2)))
                grid = info["grid" if name == "sparse" else "checkpoints"]
                self.assertEqual((info["hits"], -info["mse"]),
                                 max((r["hits"], -r["mse"]) for r in grid))
        grid = self.models["sparse"].info["grid"]
        self.assertEqual(len(grid), 12)
        self.assertEqual({row["basis"] for row in grid}, {"bank", "axes"})
        self.assertEqual({row["prior"] for row in grid}, {"global", "prototype"})

    def test_batch_independence_and_clean_guard(self):
        query, clean = self.x[1280:], self.z[1280:]
        original = query.copy()
        for name, model in self.models.items():
            with self.subTest(name=name):
                ix = np.array([3, 5, 33, 7, 42])
                together = model.transform(query)[ix]
                separate = model.transform(query[ix])
                np.testing.assert_allclose(together, separate, atol=3e-6, rtol=3e-6)
                np.testing.assert_array_equal(together.argmax(1), separate.argmax(1))
                for q in (clean, clean.astype(np.float16).astype(np.float64)):
                    np.testing.assert_array_equal(model.transform(q), q)
                np.testing.assert_array_equal(query, original)

    def test_multi_error_fixture(self):
        query, target = self.x[1280:], self.z[1280:]
        for name, model in self.models.items():
            with self.subTest(name=name):
                out = model.transform(query)
                self.assertLess(np.mean((out-target)**2), np.mean((query-target)**2))
                self.assertGreater(np.mean(out.argmax(1) == target.argmax(1)),
                                   np.mean(query.argmax(1) == target.argmax(1)))

    def test_ista_solution_for_identity_and_oblique_rows(self):
        data = np.array([[.2, 1.2, -1.2], [1., 0., -3.]])
        a, residual = c._accelerated_ista(data, np.eye(3), .5, np.zeros_like(data))
        np.testing.assert_allclose(a, [[0., .7, -.7], [.5, 0., -2.5]])
        np.testing.assert_array_equal(residual, 0.)
        # Manufacture a solution with known KKT subgradient for a nonsymmetric B.
        b = np.array([[1., .2, 0.], [0., 1., -.3], [.25, 0., 1.]])
        coeff = np.array([[0., -3., 1.], [2., 0., 1.]])
        remain = .5*np.sign(coeff)@np.linalg.inv(b.T)
        x = coeff@b+remain
        solved = c._Sparse(b, np.eye(3), np.zeros((1, 3)), .5, {})
        np.testing.assert_allclose(solved.transform(x), remain, atol=1e-10)

    def test_excluded_fold_cannot_leak_targets(self):
        x, z = fixture(12, n=96)
        changed = z.copy()
        changed[:24] = changed[:24, ::-1]
        a = c._oof(x, z)
        b = c._oof(x, changed)
        np.testing.assert_array_equal(a[:24*12], b[:24*12])

    def test_training_is_independent_of_validation_targets(self):
        x, z = fixture(10, n=120)
        bank = _response(x[:96]-z[:96])
        first = c.fit_controls(x[:96], z[:96], x[96:], z[96:], bank, 19)
        second = c.fit_controls(x[:96], z[:96], x[96:], z[96:][::-1], bank, 19)
        a, b = first["neural"], second["neural"]
        np.testing.assert_array_equal(a.context.patterns, b.context.patterns)
        np.testing.assert_array_equal(a.context.bank, b.context.bank)
        np.testing.assert_array_equal(a.mean, b.mean)
        self.assertEqual([v["train_loss"] for v in a.info["checkpoints"]],
                         [v["train_loss"] for v in b.info["checkpoints"]])

    def test_neural_warnings_preserved(self):
        original = c.MLPRegressor.partial_fit

        def mocked(net, *args, **kwargs):
            warnings.warn("synthetic optimization warning", ConvergenceWarning)
            return original(net, *args, **kwargs)

        x, z = fixture(8, n=48)
        with patch.object(c.MLPRegressor, "partial_fit", mocked), patch.object(c, "EPOCHS", (1,)):
            model = c.fit_controls(x[:32], z[:32], x[32:], z[32:], np.eye(8), 5)["neural"]
        self.assertIn({"category": "ConvergenceWarning", "message": "synthetic optimization warning"},
                      model.info["warnings"])

    def test_invalid_inputs(self):
        x, z = fixture(10, n=64)
        for args in ((x, 2*z, np.eye(10), 4), (x, z, 2*np.eye(10), 4), (x, z, np.eye(10), -1),
                     (x, z, np.ones((10, 10)), 4), (x, z, np.eye(9), 4)):
            with self.assertRaises(ValueError):
                c.fit_controls(*args[:2], x[:16], z[:16], *args[2:])
        for model in self.models.values():
            for bad in (self.x[0], self.x[:0], self.x[:, :-1], self.x[:1]*np.nan):
                with self.assertRaises(ValueError):
                    model.transform(bad)


if __name__ == "__main__":
    unittest.main()
