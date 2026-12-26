"""Independent checks for the pointwise joint-channel estimator."""

from itertools import permutations
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from scipy.special import log_softmax, logsumexp
from sklearn.base import clone, is_classifier
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import make_pipeline

from gdm_estimators import JointChannelClassifier
from segment_study.data import PARAMS, simulate
from segment_study.model import predict


def _training(core):
    k, n, p = core.shape
    return core.reshape(k * n, p), np.repeat(np.arange(k), n)


class AssignmentClassifierTests(TestCase):
    def test_locked_rule_on_new_development_inputs(self):
        # These seeds are outside the registered evaluation range.
        rng = np.random.default_rng(7466)
        for i, family in enumerate(("assigned", "perturbed", "collisions", "reverse", "null")):
            with self.subTest(family=family):
                settings = {} if i < 2 else dict(gain=1.1, noise_sd=.7,
                                                  intercept_sd=.6, shared_slope_sd=.35)
                params = dict(PARAMS, **settings)
                if i >= 2:
                    params["classes"] = 4
                core, queries, _ = simulate(family, 4806311 + i, params)
                expected, edges = predict(core, queries, params, generic=False)
                X, y = _training(core)
                names = np.array(["pump", "heater", "valve", "fan", "meter",
                                  "fuse", "motor", "switch"])[:len(core)]
                order = rng.permutation(len(X))
                model = JointChannelClassifier(**settings).fit(X[order], names[y[order]])
                np.testing.assert_array_equal(model.predict(queries), names[expected["joint"]])
                np.testing.assert_array_equal(model.classes_, np.sort(names))
                np.testing.assert_allclose(np.exp(model.channel_log_proba_), edges[names.argsort()],
                                           rtol=1e-11, atol=1e-14)

    def test_probabilities_against_direct_permutation_and_density_sum(self):
        # A small custom design with repeats and non-unit slope information.
        rng = np.random.default_rng(408)
        k = 4
        t = np.array([-1., -.5, .5, .5, .5])
        z = rng.normal(size=(k, len(t), k))
        X = np.column_stack((np.tile(t, k), z.reshape(-1, k)))
        y = np.arange(k).repeat(len(t))
        queries = rng.normal(size=(19, k + 1))
        clf = JointChannelClassifier().fit(X, y)
        # Enumerate assignments using raw calibration residuals. The common
        # drift contributes the same likelihood factor to each assignment.
        matches = np.eye(k)[list(permutations(range(k)))]
        error = z[None] - 2 * t[:, None] * matches[:, :, None]
        log_weights = log_softmax(-.5 * (error**2).sum(axis=(1, 2, 3)))
        va = 1 / (.45**-2 + len(t))
        vb = 1 / (.8**-2 + k * (t @ t))
        a = va * z.sum(axis=1)
        b = vb * ((t[:, None] * z).sum(axis=(0, 1)) - 2 * (t @ t))
        expected = []
        for row in queries:
            w = 1 + va + row[0]**2 * vb
            means = a + row[0] * (b + 2 * matches)
            likelihood = -.5 * ((row[1:] - means)**2).sum(axis=2) / w
            expected.append(log_softmax(logsumexp(likelihood + log_weights[:, None], axis=0)))
        np.testing.assert_allclose(clf.predict_log_proba(queries), expected, atol=2e-13)
        np.testing.assert_allclose(clf.predict_proba(queries), np.exp(expected), atol=2e-13)

    def test_example_and_sklearn_interface(self):
        X = [[-1, -1.7, -.1], [1, 1.7, .1], [-1, -.2, -2], [1, .2, 2]]
        y = ["насос", "насос", "клапан", "клапан"]
        rows = [[2., 3.7, .2], [-2., 0., -3.8]]
        clf = JointChannelClassifier()
        self.assertTrue(is_classifier(clf))
        self.assertIs(clf.fit(X, y), clf)
        self.assertEqual(clf.n_features_in_, 3)
        expected = ["насос", "клапан"]
        np.testing.assert_array_equal(clf.predict(rows), expected)
        self.assertEqual(clf.score(rows, expected), 1.)
        with self.assertRaises(NotFittedError):
            clone(clf).predict(rows)
        pipeline = make_pipeline(clone(clf)).fit(X, y)
        np.testing.assert_array_equal(pipeline.predict(rows), expected)
        np.testing.assert_array_equal(clf.fit(X, [11, 11, -7, -7]).predict(rows), [11, -7])

    def test_assignment_computed_once_and_predictions_are_pointwise(self):
        core, queries, _ = simulate("assigned", 4806351)
        with patch("segment_study.model.predict", side_effect=AssertionError), \
                patch("segment_study.model._linear_models", side_effect=AssertionError):
            model = JointChannelClassifier().fit(*_training(core))
            with patch("gdm_estimators.assignment._log_assignment", side_effect=AssertionError):
                many = np.tile(queries, (9, 1))
                batch = model.predict_proba(many)
                np.testing.assert_allclose(batch.sum(axis=1), 1., atol=1e-14)
                for i in (0, 7, 2047, 2048, len(many) - 1):
                    np.testing.assert_allclose(batch[i], model.predict_proba(many[[i]])[0])

    def test_rare_assignment_survives_probability_underflow(self):
        # Two permutations with log odds 16,000. The second class can explain
        # an extreme first-channel observation only via its rare assignment.
        X = [[-1, -1000, 1000], [1, 1000, -1000],
             [-1, 1000, -1000], [1, -1000, 1000]]
        model = JointChannelClassifier().fit(X, [0, 0, 1, 1])
        with np.errstate(all="raise"):
            query = [[1., 1e180, 0.]]
            np.testing.assert_allclose(model.predict_log_proba(query), [[0., -16000.]])
            np.testing.assert_array_equal(model.predict_proba(query), [[1., 0.]])
            large = model.predict_log_proba([[1e220, 1.5e220, 0.]])
            self.assertTrue(np.isfinite(large).all())

    def test_zero_load_tie_and_largest_supported_design(self):
        for k in (8, 16):
            X = np.column_stack((np.tile([-1, 1], k), np.zeros((2 * k, k))))
            model = JointChannelClassifier().fit(X, np.arange(k).repeat(2))
            np.testing.assert_allclose(np.exp(model.channel_log_proba_), 1/k)
            row = np.zeros((1, k + 1))
            self.assertEqual(model.predict(row)[0], 0)
            np.testing.assert_allclose(model.predict_proba(row), 1/k)

    def test_invalid_calibration_and_queries(self):
        X = np.array([[-1., 1., 0.], [1., 2., 0.], [-1., 0., 1.], [1., 0., 2.]])
        y = [0, 0, 1, 1]
        for name in JointChannelClassifier().get_params():
            for value in (0., -1., np.inf, np.nan, True, "2"):
                with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, name):
                    JointChannelClassifier(**{name: value}).fit(X, y)
        bad_inputs = [(X[:, :-1], y), (X, [1] * 4), (X[:-1], y[:-1]), (X, y[:-1]),
                      (X, [1, 1, 2, np.nan]), (X, np.arange(4) / 3), (X, None),
                      (np.zeros((34, 18)), np.arange(17).repeat(2))]
        for t in ([-1, 1, -2, 2], [0, 1, 0, 1], [0] * 4, [np.nan] * 4,
                  [np.inf] * 4, [-1e200, 1e200] * 2):
            bad_inputs.append((np.column_stack((t, X[:, 1:])), y))
        for bad, labels in bad_inputs:
            with self.subTest(X=bad, y=labels), self.assertRaises(ValueError):
                JointChannelClassifier().fit(bad, labels)
        clf = JointChannelClassifier()
        for method in (clf.predict, clf.predict_proba, clf.predict_log_proba):
            with self.assertRaises(NotFittedError):
                method(X)
        clf.fit(X, y)
        for row in ([1., 0., 0.], [[1., 0.]], [[1., np.nan, 0.]], [[np.inf, 0., 0.]]):
            with self.assertRaises(ValueError):
                clf.predict(row)
        with self.assertRaises(ValueError):
            clf.fit(X, [0] * 4)
        with self.assertRaises(NotFittedError):
            clf.predict(X)
