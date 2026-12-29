"""The five-profile, 19-packet witness from shared_history/THEORY.md.

These are canonical count tables. No profile or assignment inference is
assumed in fit_vote. The separate history must identify the route at test time.
"""
from fractions import Fraction
from itertools import combinations_with_replacement, permutations
import unittest

import numpy as np

from shared_history.ceiling import frontier
from shared_history.vote import fit_vote


ORDERS = tuple(permutations(range(3)))
ORBITS = ((0, 1, 2), (0, 1, 3), (0, 2, 3))
TRANSPOSE = (1, 2, 5)
MASKS = ((1, 1, 1), (0, 0, 0), (1, 1, 0), (1, 0, 1), (0, 1, 1))
ROUTES = ((0, 0, 0), (0, 3, 4), (0, 1, 2), (0, 1, 5), (0, 2, 5))


def code(z):
    a, b, c = z
    return 16*a + 4*b + c


def profiles():
    # Define target labels directly, without calling the voting procedure.
    counts = np.zeros((5, 64, 2), dtype=np.int64)
    for u, mask in enumerate(MASKS):
        counts[u, code((3, 3, 3)), 1] = 1
        for active, rep, t in zip(mask, ORBITS, TRANSPOSE, strict=True):
            for j, z in enumerate(permutations(rep)):
                counts[u, code(z), int(active and j in (0, t))] = 1
    return counts


class TestFiveProfiles(unittest.TestCase):
    def test_exact_frontier_and_three_vote_fit(self):
        counts = profiles()
        self.assertEqual(counts.sum((1, 2)).tolist(), [19]*5)
        self.assertEqual(counts[:, :, 1].sum(1).tolist(), [7, 1, 5, 5, 5])
        bounds = frontier(counts)
        self.assertEqual(bounds, tuple(Fraction(n, 95) for n in (83, 89, 91, 93, 95)))
        fitted = fit_vote(counts)
        self.assertEqual(fitted.hard.value, bounds[0])
        self.assertEqual(fitted.value, bounds[-1])
        self.assertGreater(fitted.value, bounds[3])
        np.testing.assert_array_equal(fitted.routes, ROUTES)
        np.testing.assert_array_equal(np.flatnonzero(fitted.table), [6, 7, 9, 11, 19, 56, 63])
        u, z, y = np.nonzero(counts)
        np.testing.assert_array_equal(fitted.decisions()[u, z], y)

    def test_all_routes_collapse_to_five_distinct_table_orbits(self):
        table = fit_vote(profiles()).table
        # Independently enumerate the 56 multisets and canonicalize each
        # resulting binary decision table under all six input permutations.
        packets = [z for rep in ORBITS for z in permutations(rep)] + [(3, 3, 3)]

        def reindex(z, order):
            return tuple(z[i] for i in order)

        def representative(route):
            labels = {}
            for z in packets:
                positives = sum(int(table[code(reindex(z, ORDERS[j]))]) for j in route)
                labels[z] = int(positives >= 2)
            return min(tuple(labels[reindex(z, g)] for z in packets) for g in ORDERS)

        keys = [representative(r) for r in combinations_with_replacement(range(6), 3)]
        self.assertEqual(len(keys), 56)
        self.assertEqual(sorted(keys.count(k) for k in set(keys)), [2, 6, 6, 6, 36])
        self.assertEqual(set(keys), {representative(r) for r in ROUTES})


if __name__ == "__main__":
    unittest.main()
