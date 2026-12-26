"""Synthetic checks of paired_study/THEORY.md without any evaluation data."""
from itertools import permutations, product
import unittest

import numpy as np

from paired_study.channels import templates
from paired_study.profiles import gaussian, learn, shell, standardize


class TestProfileTheory(unittest.TestCase):
    def setUp(self):
        basis = np.eye(5)
        self.z = 2.5 * basis - 0.5
        self.b = basis + 0.25 * basis[[2, 2, 3, 4, 2]]
        self.group = (0, 1, 4)
        self.calibration = self.z + 3 * self.b
        self.bank = learn(self.calibration, self.z)
        self.c, self.i, self.t = np.array(list(product(range(5), range(5), (-4, -2, 2, 4)))).T
        self.x = self.z[self.c] + self.t[:, None] * self.b[self.i]

    def test_exact_grid_and_selectors(self):
        np.testing.assert_array_equal(standardize(self.z), self.z)
        for data in (self.x, self.calibration):
            np.testing.assert_array_equal(data.astype(np.float16).astype(float), data)
        np.testing.assert_array_equal(self.bank, 0.8 * self.b)
        # Work in units of one quarter, so all squared excesses below are exact integers.
        qx = (4 * self.x).astype(np.int64)
        qb = (4 * self.b).astype(np.int64)
        candidates = qx[:, None, :] - self.t[:, None, None] * qb
        delta16 = (candidates**2).sum(axis=2) - 16 * 5
        correct = np.arange(5) == self.i[:, None]
        np.testing.assert_array_equal(delta16 == 0, correct)
        self.assertEqual(np.abs(delta16[~correct]).min(), 16)
        np.testing.assert_array_equal(shell(self.bank)(self.x), self.z[self.c])

        mistakes = ((self.t == 2) & (self.c != self.i)) | ((self.t == -2) & (self.c == self.i))
        self.assertEqual(mistakes.sum(), 25)
        np.testing.assert_array_equal(delta16.min(axis=1) < 0, mistakes)
        # Every tied minimizer gives the claimed correctness indicator.
        minimum = delta16 == delta16.min(axis=1, keepdims=True)
        wrong = candidates.argmax(axis=2) != self.c[:, None]
        self.assertTrue(np.all(~minimum | (wrong == mistakes[:, None])))
        for shrink in (1.0, 0.5, 0.1, 0.01, 0.001, 1e-6):
            with self.subTest(shrink=shrink):
                pred = gaussian(self.bank, self.z, shrink)(self.x).argmax(axis=1)
                np.testing.assert_array_equal(pred != self.c, mistakes)
                # With eta=1/5 the conditional probabilities are 16/20 and 1/20.
                self.assertEqual(np.where(pred == self.c, 16, 1).sum(), 1225)

    def test_affine_obstructions(self):
        for i, j in permutations(self.group, 2):
            pos = self.z[:, None] + 4 * self.b
            neg = self.z[:, None] - 4 * self.b
            np.testing.assert_array_equal(8 * pos[i, j], 3 * pos[j, j] + 5 * pos[j, i])
            np.testing.assert_array_equal(8 * neg[i, i], 3 * neg[j, i] + 5 * neg[j, j])
        # Every affine prediction induces convex winner sets. Enumerate all
        # correctness masks on each nine-point slice consistent with these triples.
        def min_errors(t):
            best = 9
            for bits in product((False, True), repeat=9):
                ok = np.array(bits).reshape(3, 3)
                for i, j in permutations(range(3), 2):
                    middle = ok[i, j] if t > 0 else ok[i, i]
                    if middle and ok[j, j] and ok[j, i]:
                        break
                else:
                    best = min(best, 9 - sum(bits))
            return best
        self.assertEqual(min_errors(4), 3)
        self.assertEqual(min_errors(-4), 2)

    def test_coordinatewise_cost_obstructions(self):
        count = 0
        for c, i in product(self.group, repeat=2):
            t = -2 if i == c else 2
            y = self.z[c] + t * (self.b[i] - self.b)
            by_size = np.sort(np.abs(y), axis=1)
            target = np.array([0.0, 0.5, 0.5, 0.5, 1.5])
            preferred = (by_size == target).all(axis=1)
            self.assertTrue(preferred.any())
            self.assertTrue((y[preferred].argmax(axis=1) != c).all())
            if t > 0:
                self.assertTrue((by_size >= target).all())
            else:
                # Another wrong inverse may have smaller cost. It suffices to
                # exclude the clean candidate since every other one is wrong.
                self.assertTrue((by_size[i] >= target).all())
                self.assertFalse(preferred[i])
                self.assertTrue((np.delete(y, i, axis=0).argmax(axis=1) != c).all())
            count += 1
        self.assertEqual(count, 9)

    def test_unavoidable_collision_and_gate(self):
        left = self.z[0] + 2.5 * self.b[1]
        right = self.z[1] + 2.5 * self.b[0]
        np.testing.assert_array_equal(left, right)
        self.assertNotEqual(self.z[0].argmax(), self.z[1].argmax())
        balanced = self.z[0] + 4 * (self.b[1] - self.b[0])
        self.assertEqual(balanced.sum(), 0.0)
        self.assertEqual(shell(self.bank)(balanced[None])[0].argmax(), 1)

    def test_noisy_calibration_and_gap_condition(self):
        rng = np.random.default_rng(907)
        d = 9
        b = templates(d, 175)
        s = b.sum(axis=1)
        r = b / s[:, None]
        paired = np.tile(np.arange(d), 6)
        t = rng.choice([-1, 1], size=len(paired)) * rng.uniform(1, 9, len(paired))
        z = standardize(rng.normal(size=(len(t), d)))
        noisy = (z + t[:, None] * b[paired]).astype(np.float16).astype(float)
        learned = learn(noisy, z)
        np.testing.assert_array_equal(learned != 0, r != 0)
        nu = 2**-11 * (np.sqrt(d - 1) + 9) + 2**-25
        delta = 2 * nu / (1 - nu)
        gamma = np.linalg.norm(learned - r, axis=1)
        upper = (np.sqrt(2) + 2 * np.linalg.norm(r, axis=1)) * delta / (s - 2 * delta)
        self.assertTrue(np.all(gamma <= upper))

        n = 1024
        z = standardize(rng.normal(size=(n, d)))
        i = rng.integers(d, size=n)
        amplitude = rng.choice([-1, 1], size=n) * rng.uniform(1, 9, n) * s[i]
        clean_observation = z + amplitude[:, None] * r[i]
        observed = clean_observation.astype(np.float16).astype(float)
        q = np.abs(observed.sum(axis=1) - amplitude)
        self.assertTrue(np.all(np.abs(amplitude) - q > 0.1))
        eps = np.linalg.norm(observed - clean_observation, axis=1)
        error = (eps[:, None] + np.abs(amplitude[:, None]) * gamma
                 + q[:, None] * np.linalg.norm(learned, axis=1))
        ideal = clean_observation[:, None] - amplitude[:, None, None] * r
        lengths = np.linalg.norm(ideal, axis=2)
        bound = (2 * lengths + error) * error
        index = np.arange(n)
        separated = ((np.abs(lengths**2 - d) > bound + bound[index, i, None])
                     | (i[:, None] == np.arange(d))).all(axis=1)
        self.assertGreater(separated.sum(), n // 2)
        prediction = shell(learned)(observed)
        expected = observed - observed.sum(axis=1, keepdims=True) * learned[i]
        np.testing.assert_allclose(prediction[separated], expected[separated], atol=1e-12)
        actual = np.linalg.norm(prediction - z, axis=1)
        self.assertTrue(np.all(actual[separated] <= error[index, i][separated] + 1e-12))
        top_two = np.sort(z, axis=1)[:, -2:]
        stable = separated & (top_two[:, 1] - top_two[:, 0] > np.sqrt(2) * error[index, i])
        self.assertGreater(stable.sum(), n // 2)
        np.testing.assert_array_equal(prediction[stable].argmax(axis=1), z[stable].argmax(axis=1))


if __name__ == "__main__":
    unittest.main()
