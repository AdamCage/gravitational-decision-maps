"""Independent finite searches and synthetic API checks for IntervalGapClassifier."""
from itertools import combinations_with_replacement, product
import unittest

import numpy as np
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from gdm_estimators import gap


eq = np.testing.assert_array_equal


def _brute_separator(x, y):
    # Enumerate all (a,b], including the empty set. Compare exact count
    # numerators on a common denominator. Keep the first maximizing interval.
    endpoints = [-np.inf, *sorted(set(x) | set(y))]
    best = -1
    for i, lo in enumerate(endpoints):
        for hi in endpoints[i:]:
            a = sum(lo < v <= hi for v in x)
            b = sum(lo < v <= hi for v in y)
            contrast = abs(a*len(y) - b*len(x))
            if contrast > best:
                best = contrast
                interval = (lo, hi)
                masses = [a/len(x), b/len(y)]
    return interval, masses


def _brute_threshold(g, gain):
    # -inf is the unmodified action. In a tie take the first, hence the
    # smallest threshold, with all equal gaps moved as a single block.
    return max([-np.inf, *sorted(set(g))], key=lambda t: sum(
        v for a, v in zip(g, gain, strict=True) if a <= t))


def _direct_fit(x, y):
    # A separate end-to-end search uses 0/1 errors, never the gain formula.
    scores = []
    for row in x:
        j, k = sorted(range(len(row)), key=lambda i: -float(row[i]))[:2]
        scores.append((j, k, (float(row[j])-float(row[k]))/2.))
    rules = [-np.inf, *sorted({v for _, _, v in scores})]
    return min(rules, key=lambda t: sum((k if v <= t else j) != target
                                        for (j, k, v), target in zip(scores, y, strict=True)))


class TestExactOptimization(unittest.TestCase):
    def test_all_interval_contrasts_small_unequal_samples(self):
        samples = [v for n in range(1, 5)
                   for v in combinations_with_replacement((0., .25, 1., 1.5), n)]
        for x, y in product(samples, repeat=2):
            expected, masses = _brute_separator(x, y)
            actual, observed = gap._separator(np.array(x[::-1]), np.array(y))
            self.assertEqual(actual, expected)
            eq(observed, masses)

    def test_all_thresholds_small_tied_samples(self):
        for n in range(1, 5):
            for g in combinations_with_replacement((0., .5, 1.), n):
                for gain in product((-1, 0, 1), repeat=n):
                    actual = gap._threshold(np.array(g[::-1]), np.array(gain[::-1]))
                    self.assertEqual(actual, _brute_threshold(g, gain))

    def test_public_fit_matches_full_multiclass_search(self):
        rng = np.random.default_rng(12813)
        for d in (2, 3, 10):
            for _ in range(12):
                x = rng.integers(-5, 6, (37, d))
                y = rng.integers(0, d, len(x))
                domain = rng.permutation([0]*11 + [1]*26)
                model = gap.IntervalGapClassifier().fit(x, y, regime=domain)
                self.assertEqual(model.pooled_, _direct_fit(x, y))
                for mode in (0, 1):
                    idx = domain == mode
                    self.assertEqual(model.thresholds_[mode], _direct_fit(x[idx], y[idx]))
                top = np.sort(x, axis=1)
                g = (top[:, -1]-top[:, -2])/2.
                interval, masses = _brute_separator(g[domain == 0].tolist(), g[domain == 1].tolist())
                self.assertEqual(model.interval_, interval)
                eq(model.fractions_, masses)
                eq(model.calibration_counts_, [11, 26])
                eq(model.classes_, np.arange(d))


class TestGapDecisions(unittest.TestCase):
    def setUp(self):
        # Mode 0 has small gaps, and only its two smallest need switching.
        self.x = np.array([[1, 0], [1, 0], [2, 0], [4, 0], [5, 0], [6, 0]])
        self.y = np.array([1, 1, 0, 0, 0, 0])
        self.mode = np.array([0, 0, 0, 1, 1, 1])
        self.m = gap.IntervalGapClassifier().fit(self.x, self.y, regime=self.mode)

    def test_exact_ties_and_first_class_priority(self):
        # Gain tie at .5 and 1.5. Zero improvement over raw keeps raw.
        self.assertEqual(gap._threshold(np.array([.5, 1., 1.5]), np.array([1, -1, 1])), .5)
        self.assertEqual(gap._threshold(np.array([0., 0.]), np.array([1, -1])), -np.inf)
        x = [[4, 4, 4], [1, 3, 3], [4, 4, 4], [1, 3, 3]]
        model = gap.IntervalGapClassifier().fit(x, [1, 2, 1, 2], regime=[0, 0, 1, 1])
        eq(model.predict(x), [1, 2, 1, 2])
        self.assertEqual(model.pooled_, 0.)
        # Equal maximal contrasts at two intervals. Pick first extrema.
        interval, masses = gap._separator(np.array([0., 2.]), np.array([1., 3.]))
        self.assertEqual(interval, (-np.inf, 0.))
        eq(masses, [.5, 0.])

    def test_window_omits_own_row_and_matches_explicit_deletion(self):
        q = np.array([[1, 0], [5, 0], [6, 0], [1, 0], [0, 7], [2, 0], [0, 1]])
        decision = self.m.decide(q)
        self.assertIsInstance(decision, gap.GapDecision)
        eq(self.m.predict(q), decision.labels)
        eq(self.m.predict(q[::-1])[::-1], decision.labels)
        for i in range(len(q)):
            other = np.delete(q, i, 0)
            fraction = np.mean(abs(other[:, 0]-other[:, 1])/2 <= 1.)
            self.assertEqual(decision.fraction[i], fraction)
            self.assertEqual(decision.regime[i], int(fraction < .5))
            altered = q.copy()
            altered[i] = [1000, -1000]
            alt = self.m.decide(altered)
            self.assertEqual(alt.regime[i], decision.regime[i])
            self.assertEqual(alt.fraction[i], decision.fraction[i])

    def test_interval_endpoints_and_threshold_inclusion(self):
        # Empirical maximal interval is (1, 2]. The same references are
        # re-used as query scores here only for an endpoint unit test.
        x = np.array([[2, 0], [6, 0], [4, 0], [4, 0]])
        model = gap.IntervalGapClassifier().fit(x, [0, 0, 1, 1], regime=[0, 0, 1, 1])
        self.assertEqual(model.interval_, (1., 2.))
        out = model.decide(x)
        eq(out.fraction, [2/3, 2/3, 1/3, 1/3])
        eq(out.regime, [1, 1, 0, 0])
        eq(out.switched, [True, False, False, False])
        eq(self.m.decide(self.x[:3]).switched, [True, True, False])

    def test_fallback_is_pooled_not_necessarily_raw(self):
        singleton = self.m.decide(self.x[:1])
        eq(singleton.regime, [-1])
        eq(singleton.labels, [1])
        self.assertTrue(np.isnan(singleton.fraction).all())
        x = np.tile(self.x[:3], (3, 1))
        model = gap.IntervalGapClassifier().fit(x, [1, 1, 0]*3, regime=[0]*3+[1]*6)
        eq(model.fractions_, [0., 0.])
        result = model.decide(x)
        eq(result.regime, np.full(len(x), -1))
        eq(result.labels, model.predict_pooled(x))
        self.assertTrue(np.isnan(result.fraction).all())

    def test_context_switch_and_exact_binary_midpoint(self):
        self.assertEqual(self.m.predict([[1, 0], [1, 0]])[0], 1)
        self.assertEqual(self.m.predict([[1, 0], [5, 0]])[0], 0)
        # When both computed distances are exactly .5, first mode wins.
        d = self.m.decide([[1, 0], [5, 0], [2, 0]])
        eq(d.fraction, [.5, 1., .5])
        eq(d.regime, [0, 0, 0])

    def test_input_validation(self):
        bad = ([], [1, 2], [[1]], [[0., np.inf]], [[0., np.nan]], [[0., 1e101]],
               [[0., "a"]], [[0., 1., 2.]], np.empty((0, 2)))
        for x in bad:
            for fn in (self.m.decide, self.m.predict, self.m.predict_pooled):
                with self.assertRaises(ValueError):
                    fn(x)
        unfitted = clone(self.m)
        for fn in (unfitted.decide, unfitted.predict, unfitted.predict_pooled):
            with self.assertRaises(NotFittedError):
                fn(self.x)
        for regime in (self.mode[:-1], self.mode[:, None], self.mode.astype(float),
                       np.ones(6, int), self.mode + 1, self.mode * 2):
            with self.assertRaises(ValueError):
                unfitted.fit(self.x, self.y, regime=regime)
        for y in (self.y[:-1], self.y[:, None], self.y.astype(float), self.y-1, self.y+1):
            with self.assertRaises(ValueError):
                unfitted.fit(self.x, y, regime=self.mode)


if __name__ == "__main__":
    unittest.main()
