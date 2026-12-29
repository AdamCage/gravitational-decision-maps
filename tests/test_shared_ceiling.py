"""Independent finite-law checks using only synthetic canonical count tables."""
from fractions import Fraction as F
from itertools import combinations_with_replacement, permutations, product
import unittest
from unittest.mock import patch

import numpy as np

from gdm_estimators.roster import PERMS
from shared_history import ceiling


ORDERS = tuple(permutations(range(3)))
PACKETS = tuple(product(range(4), repeat=3))


def code(z):
    a, b, c = map(int, z)
    return 16*a + 4*b + c


def reorder(z, p):
    return tuple(z[i] for i in p)


def direct(counts):
    """Enumerate all 6**M choices, including the first, pushing each row forward."""
    people, _, classes = counts.shape
    support = []
    for mass in counts:
        denom = sum(map(int, mass.flat)) * people
        support.append([(PACKETS[x], y, F(int(mass[x, y]), denom)) for x, y in zip(*np.nonzero(mass))])
    best = -1
    for assignment in product(range(6), repeat=people):
        pooled = [[F(0)]*classes for _ in PACKETS]
        for rows, j in zip(support, assignment, strict=True):
            for z, y, weight in rows:
                pooled[code(reorder(z, ORDERS[j]))][y] += weight
        value = sum(map(max, pooled))
        if value > best:
            best, perm = value, assignment
            table = [row.index(max(row)) for row in pooled]
    return best, perm, table


class TestSharedCeiling(unittest.TestCase):
    def test_six_people_all_permutations_and_incoming_assignments(self):
        # Distinguish all slot orders on a single orbit with three distinct symbols.
        self.assertEqual(tuple(map(tuple, PERMS)), ORDERS)
        states = list(permutations((0, 1, 2)))
        counts = np.zeros((6, 64, 6), dtype=np.int16)
        for u, order in enumerate(ORDERS):
            for z in states:
                counts[u, code(z), states.index(reorder(z, order))] = u+1
        frozen = counts.copy()
        result = ceiling.solve(counts)
        np.testing.assert_array_equal(counts, frozen)
        self.assertIsInstance(result.value, F)
        self.assertEqual(result.value, 1)
        self.assertEqual(result.total, 6**5)
        self.assertEqual(result.perms, tuple(range(6)))
        self.assertEqual(result.table.shape, (64,))
        self.assertIn(result.table.dtype.kind, "iu")
        for u, j in enumerate(result.perms):
            for g in ORDERS:
                selector = tuple(g.index(k) for k in ORDERS[j])
                for z in PACKETS:
                    index = code(reorder(reorder(z, g), selector))
                    self.assertEqual(index, code(reorder(z, ORDERS[j])))
                    if z in states:
                        self.assertGreater(counts[u, code(z), result.table[index]], 0)
                    else:
                        self.assertEqual(result.table[index], 0)

    def test_exact_value_witness_and_ties_match_unrestricted_enumeration(self):
        rng = np.random.default_rng(86425)
        for people in (2, 3):
            mass = np.zeros((people, 64, 3), dtype=np.int64)
            for u in range(people):
                for _ in range(43+7*u):
                    mass[u, rng.integers(64), rng.integers(3)] += 1
            expected, choice, table = direct(mass)
            result = ceiling.solve(mass)
            self.assertEqual(result.value, expected)
            self.assertEqual(result.perms, choice)
            self.assertEqual(result.total, 6**(people-1))
            np.testing.assert_array_equal(result.table, table)

    def test_enumerating_tables_before_selectors_for_every_person_and_assignment(self):
        # Only three observable codes. Optimize over 2**3 shared tables directly,
        # permitting a different best response for each of the 6 incoming orders.
        states = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
        rows = [[[3, 0], [1, 4], [1, 1]], [[0, 7], [3, 6], [1, 4]], [[1, 2], [4, 1], [6, 0]]]
        counts = np.zeros((len(rows), 64, 2), dtype=np.int64)
        counts[:, list(map(code, states))] = rows
        best = F(0)
        for labels in product(range(2), repeat=3):
            h = dict(zip(states, labels, strict=True))
            total = F(0)
            for person in rows:
                n = sum(map(sum, person))
                for g in ORDERS:
                    def hits(p):
                        return sum(person[i][h[reorder(reorder(z, g), p)]] for i, z in enumerate(states))
                    total += F(max(map(hits, ORDERS)), n*6*len(rows))
            best = max(best, total)
        self.assertEqual(ceiling.solve(counts).value, best)

    def test_people_are_weighted_equally_and_lexicographic_ties_are_stable(self):
        for people in range(2, 7):
            counts = np.zeros((people, 64, people), dtype=np.uint64)
            for i in range(people):
                counts[i, 0, people-1-i] = (i+1)**4
            result = ceiling.solve(counts)
            self.assertEqual(result.value, F(1, people))
            self.assertEqual(result.perms, (0,)*people)
            self.assertEqual(result.total, 6**(people-1))
            np.testing.assert_array_equal(result.table, np.zeros(64, dtype=int))

    def test_large_unsigned_counts_are_exact_even_if_person_total_overflows(self):
        big = 2**64-1
        counts = np.zeros((2, 64, 2), dtype=np.uint64)
        counts[0, 0] = [big, big-1]
        counts[1, 0] = [big-2, big-2]
        result = ceiling.solve(counts)
        expected = (F(big, 2*big-1)+F(1, 2))/2
        self.assertEqual(float(expected), .5)
        self.assertGreater(result.value, F(1, 2))
        self.assertEqual(result.value, expected)
        self.assertEqual(result.table[0], 0)
        self.assertEqual(ceiling.frontier(counts), (expected, expected))

    def test_frontier_against_all_shared_tables_and_per_assignment_selectors(self):
        # A three-code orbit allows us to exhaust all eight binary tables.
        # Independently optimize over the available tables AND six selectors
        # for each (person, g), with no partition or alignment assumption.
        states = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
        counts = np.zeros((4, 64, 2), dtype=int)
        rows = [[[5, 1], [1, 0], [3, 0]], [[0, 5], [0, 4], [1, 7]],
                [[1, 2], [4, 1], [6, 0]], [[3, 5], [2, 1], [4, 7]]]
        counts[:, list(map(code, states))] = rows
        table_scores = []
        for labels in product(range(2), repeat=3):
            h = dict(zip(states, labels, strict=True))
            scores = []
            for person in rows:
                n = sum(map(sum, person))
                for g in ORDERS:
                    hits = max(sum(person[i][h[reorder(reorder(z, g), p)]]
                                   for i, z in enumerate(states)) for p in ORDERS)
                    scores.append(F(hits, n*6*len(rows)))
            table_scores.append(scores)
        expected = tuple(
            max(sum(map(max, zip(*tables, strict=True)))
                for tables in combinations_with_replacement(table_scores, k))
            for k in range(1, len(rows)+1))
        observed = ceiling.frontier(counts)
        self.assertEqual(observed, expected)
        self.assertTrue(all(isinstance(x, F) for x in observed))
        self.assertTrue(all(x < y for x, y in zip(observed, observed[1:])))

    def test_frontier_weights_people_and_solves_each_nonsingleton_once(self):
        # All people use the same fixed code, but each has a different class.
        # One table can recover one person even if query counts vary sharply.
        for m in (2, 5, 6):
            counts = np.zeros((m, 64, m), dtype=np.int64)
            for i in range(m):
                counts[i, 0, i] = 3**i
            with patch.object(ceiling, "solve", wraps=ceiling.solve) as solver:
                values = ceiling.frontier(counts)
            self.assertEqual(values, tuple(F(i+1, m) for i in range(m)))
            subsets = [tuple(call.args[0][:, 0].argmax(axis=1)) for call in solver.call_args_list]
            self.assertEqual(len(set(subsets)), 2**m-m-1)
            self.assertEqual(len(subsets), len(set(subsets)))

    def test_frontier_endpoints_and_invariance_to_reordering(self):
        rng = np.random.default_rng(81462)
        mass = rng.integers(0, 4, size=(5, 64, 4))
        values = ceiling.frontier(mass)
        self.assertEqual(values[0], ceiling.solve(mass).value)
        named = sum(F(int(a.max(axis=1).sum()), int(a.sum())) for a in mass)/len(mass)
        self.assertEqual(values[-1], named)
        self.assertEqual(values, tuple(sorted(values)))
        shifted = np.empty_like(mass)
        for u, order in enumerate(ORDERS[1:]):
            for z in PACKETS:
                shifted[4-u, code(reorder(z, order))] = mass[u, code(z)]*(u+1)
        self.assertEqual(ceiling.frontier(shifted), values)

    def test_colliding_histories_can_prevent_attainment(self):
        # Opposite labels on the same packet. The informed selector can move
        # them apart, while an identical history gives no clue about the person.
        counts = np.zeros((2, 64, 2), dtype=int)
        counts[0, code((0, 1, 2)), 0] = 1
        counts[1, code((0, 1, 2)), 1] = 1
        self.assertEqual(ceiling.solve(counts).value, 1)
        # A fixed all-zero history forces one common selector for all (u,g).
        # For each possible selector, optimize the shared table on its actual inputs.
        for p in ORDERS:
            pooled = np.zeros((64, 2), dtype=int)
            for u, z, y in zip(*np.nonzero(counts)):
                for g in ORDERS:
                    x = code(reorder(reorder(PACKETS[z], g), p))
                    pooled[x, y] += counts[u, z, y]
            self.assertEqual(F(int(pooled.max(axis=1).sum()), int(pooled.sum())), F(1, 2))

    def test_invalid_profiles_are_rejected(self):
        for shape in ((1, 64, 2), (7, 64, 2), (3, 63, 2), (3, 64, 0), (3, 64), ()):
            with self.assertRaises(ValueError):
                ceiling.solve(np.ones(shape, dtype=int))
        for dtype in (float, bool, complex, str):
            with self.assertRaises(ValueError):
                ceiling.solve(np.ones((2, 64, 2), dtype=dtype))
        for bad in (-1, 0):
            counts = np.ones((3, 64, 2), dtype=int)
            counts[1] = bad
            with self.assertRaises(ValueError):
                ceiling.solve(counts)
            with self.assertRaises(ValueError):
                ceiling.frontier(counts)


if __name__ == "__main__":
    unittest.main()
