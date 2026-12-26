"""Development-only checks for the bounded continuation feasibility study."""

from dataclasses import replace
from hashlib import sha256
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from tangent_study.data import GEN, PROTOCOL_PATH, SHARED, make_world, seeds
from tangent_study.model import Geometry, LIMIT, Trained, exact_distance


class TangentStudyTests(unittest.TestCase):
    def setUp(self):
        threads = threadpool_limits(limits=1)
        self.addCleanup(threads.restore_original_limits)

    def test_registered_protocol_and_seed_separation(self):
        self.assertEqual(sha256(PROTOCOL_PATH.read_bytes()).hexdigest(),
                         "4f318f3fd9e0121fcd087d1df5ca855509d81da403fe379147c10f4306d3eb38")
        self.assertTrue(set(seeds("evaluation")).isdisjoint(seeds("development")))
        self.assertEqual(len(seeds("evaluation")), 100)
        self.assertEqual(len(set(GEN["positive"] + GEN["controls"])), 8)

    def test_matched_worlds_and_group_holdout(self):
        base = make_world("parallel", 11)
        for f in SHARED:
            w = make_world(f, 11)
            self.assertEqual(base.core.fingerprint(), w.core.fingerprint())
            if f == "permuted":
                np.testing.assert_array_equal(w.query, base.query)
                np.testing.assert_array_equal(w.truth, 1-base.truth)
        folds = list(base.core.splits())
        self.assertEqual(len(folds), 4)
        for train, valid in folds:
            self.assertFalse(set(train.fragment) & set(valid.fragment))
            self.assertEqual(len(np.unique(valid.fragment)), 4)
        corrupted = base.core.fold.copy()
        corrupted[0] = (corrupted[0] + 1) % 4
        with self.assertRaises(ValueError):
            list(replace(base.core, fold=corrupted).splits())

    def test_curve_minimum_against_polynomial_roots(self):
        rng = np.random.default_rng(998)
        offsets = rng.normal(size=(8, 12, 5))
        v = rng.normal(size=(12, 5))
        c = rng.normal(size=(12, 5))
        c[0] = c[1] = v[0] = 0.0
        # A symmetric parabola viewed from above its apex has three stationary
        # points. Testing both minima guards against returning the middle root.
        v[2], c[2], offsets[0, 2] = np.eye(5)[0], 2*np.eye(5)[1], np.eye(5)[1]
        result = exact_distance(offsets, v, c)
        self.assertAlmostEqual(result[0, 2], .75)
        for i, j in np.ndindex(result.shape):
            x, a, b = offsets[i, j], v[j], c[j]
            coef = [0.5*(b @ b), 1.5*(a @ b), a @ a-x @ b, -x @ a]
            candidates = [-LIMIT, LIMIT] + [r.real for r in np.roots(coef)
                                             if abs(r.imag) < 1e-10 and abs(r.real) <= LIMIT]
            expected = min(np.linalg.norm(x-s*a-0.5*s**2*b)**2 for s in candidates)
            self.assertAlmostEqual(float(result[i, j]), expected, places=10)

    def test_invariant_and_axis_orientation(self):
        for f in ("invariant", "slow_bend"):
            w = make_world(f, 13)
            model = Geometry.fit(w.core)
            answers = model.predict(w.query)
            flipped = replace(model, axis=-model.axis, tangent=-model.tangent).predict(w.query)
            for name in answers:
                np.testing.assert_array_equal(answers[name], flipped[name])
                if f == "invariant":
                    np.testing.assert_array_equal(answers[name], answers["center"])

    def test_fallback_is_inductive_and_decoupled_from_test_batch(self):
        case = make_world("isotropic", 12)
        model = Trained.fit(case.core)
        self.assertFalse(model.gate)
        p = model.predict(case.query)
        subset = model.predict(case.query[:7])
        for name, labels in p.items():
            np.testing.assert_array_equal(labels[:7], subset[name])
            if name.startswith("gated_"):
                np.testing.assert_array_equal(labels, p["cv_champion"])


if __name__ == "__main__":
    unittest.main()
