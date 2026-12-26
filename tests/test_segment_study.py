"""Development data and algebra checks for the multichannel segment study."""

from hashlib import sha256
from itertools import permutations
import unittest

import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from segment_study.audit import METHODS, SPEC_PATH, seeds
from segment_study.data import PARAMS, simulate
from segment_study.model import certificate, estimate, marginals, predict


class SegmentTests(unittest.TestCase):
    def setUp(self):
        limits = threadpool_limits(limits=1)
        self.addCleanup(limits.restore_original_limits)

    def test_registration(self):
        self.assertEqual(sha256(SPEC_PATH.read_bytes()).hexdigest(),
                         "a283c1917b8cdbb7af074a46af3b02199ca72a5fb1af5239ef2f0ee60fbd17f1")
        self.assertTrue(set(seeds("evaluation")).isdisjoint(seeds("development")))

    def test_subset_sum_matches_all_permutations(self):
        rng = np.random.default_rng(42)
        for k in (2, 3, 5, 7):
            s = rng.normal(size=(k, k))*3
            assignments = np.asarray(list(permutations(range(k))))
            probs = softmax(s[np.arange(k), assignments].sum(axis=1))
            edges = np.stack([np.bincount(a, weights=probs, minlength=k) for a in assignments.T])
            np.testing.assert_allclose(marginals(s), edges, atol=1e-12)
            shifted = s + rng.normal(size=k) + rng.normal(size=(k, 1))
            np.testing.assert_allclose(marginals(shifted), edges, atol=1e-12)

    def test_common_calibration_and_orthogonal_design(self):
        base, _, y = simulate("assigned", 1010)
        for name in ("saturation", "reverse"):
            core, x, labels = simulate(name, 1010)
            np.testing.assert_array_equal(core, base)
            np.testing.assert_array_equal(labels, y)
            np.testing.assert_allclose(core[:, :, 0].mean(axis=1), 0, atol=1e-12)
            np.testing.assert_allclose((core[:, :, 0]**2).sum(axis=1), 1)
            self.assertLess(np.abs(core[:, :, 0]).max(), np.abs(x[:, 0]).min())

    def test_blind_pointwise_prediction(self):
        core, x, _ = simulate("perturbed", 1011)
        p, _, d = predict(core, x, PARAMS, diagnostics=True)
        q, _ = predict(core, x[:8], PARAMS)
        self.assertEqual(set(p), set(METHODS))
        for k in p:
            np.testing.assert_array_equal(p[k][:8], q[k])
        np.testing.assert_array_equal(p["joint"][d["tight"]], p["max_mixture"][d["tight"]])

    def test_certificate_random_mixtures(self):
        rng = np.random.default_rng(514)
        b = rng.normal(size=(1500, 8))
        z = rng.normal(size=(1500, 8, 8))*3
        coarse, tight = certificate(b, z)
        self.assertFalse(np.any(coarse & ~tight))
        self.assertGreater(tight.sum(), coarse.sum())
        full = (b+np.logaddexp.reduce(z, axis=2)).argmax(axis=1)
        approx = (b+z.max(axis=2)).argmax(axis=1)
        np.testing.assert_array_equal(full[tight], approx[tight])

    def test_strict_two_class_witness(self):
        # Nominal h=2 and unit slope variance. Joint likelihood has twice the
        # within-row log odds because the opposite row contains concordant data.
        t = np.repeat([-np.sqrt(.1025), -.15, .15, np.sqrt(.1025)], 4)
        slopes = np.eye(2)*.5
        core = np.zeros((2, len(t), 3))
        core[:, :, 0] = t
        core[:, :, 1:] = t[None, :, None]*slopes[:, None]
        _, b, va, vb, *_ = estimate(core, PARAMS)
        w = 1+va+4*vb
        # Solve (e-d)(e+d-4)/w=-1.4 with e=d+1.
        d = (3-1.4*w)/2
        residual = np.array([[d+1, d-1], [d+2, d]])
        mu = -residual
        core[:, :, 1:] += mu[:, None, :]/(16*va)
        x = np.array([[2, *(2*b)]])
        p, _ = predict(core, x, PARAMS, generic=False)
        self.assertEqual(p["joint"][0], 0)
        self.assertEqual(p["independent"][0], 1)


if __name__ == "__main__":
    unittest.main()
