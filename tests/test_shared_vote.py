"""Synthetic tests for the three-route OrbitVote training rule."""
from fractions import Fraction as F
from itertools import permutations, product
import unittest

import numpy as np

from shared_history.ceiling import solve
from shared_history.vote import Vote, fit_vote


ORDERS = tuple(permutations(range(3)))
PACKETS = tuple(product(range(4), repeat=3))


def code(z):
    x, y, w = z
    return 16*x + 4*y + w


def reference(counts):
    """Use direct forward permutations and all 216 ordered triples, including repeats."""
    people, _, classes = counts.shape
    sizes = [sum(map(int, a.flat)) for a in counts]
    pooled = []
    for z in range(64):
        scores = [sum(F(int(counts[u, z, y]), sizes[u]) for u in range(people))
                  for y in range(classes)]
        pooled.append(scores.index(max(scores)))
    candidates = [list(solve(counts).table), pooled]
    for person in counts:
        candidates.append([max(range(classes), key=row.__getitem__) if row.any() else fallback
                           for row, fallback in zip(person, pooled, strict=True)])
    best = None
    for i, h in enumerate(candidates):
        # The vote is a mode of class labels, with the smaller label first.
        by_code = [[int(h[code(tuple(z[j] for j in p))]) for p in ORDERS] for z in PACKETS]
        routes = []
        accuracy = F(0)
        for person, n in zip(counts, sizes, strict=True):
            support = np.flatnonzero(person.any(axis=1))
            max_hits = -1
            for triple in product(range(6), repeat=3):
                hits = 0
                for z in support:
                    votes = [by_code[z][j] for j in triple]
                    chosen = min(votes, key=lambda y: (-votes.count(y), y))
                    hits += int(person[z, chosen])
                if hits > max_hits:
                    max_hits = hits
                    route = triple
            routes.append(route)
            accuracy += F(max_hits, people*n)
        if best is None or accuracy > best[0]:
            best = accuracy, i, h, routes
    return best


class TestOrbitVote(unittest.TestCase):
    def test_strict_separation_on_six_permutations(self):
        counts = np.zeros((2, 64, 2), dtype=int)
        for a, b, c in ORDERS:
            z = code((a, b, c))
            counts[0, z, int(a > b)] = 1
            counts[1, z, int(sum((a > b, b > c, c > a)) >= 2)] = 1
        vote = fit_vote(counts)
        self.assertIsInstance(vote, Vote)
        self.assertEqual(vote.hard.value, F(5, 6))
        self.assertEqual(vote.value, 1)
        np.testing.assert_array_equal(vote.routes, [[0, 0, 0], [0, 3, 4]])
        predictions = vote.decisions()
        self.assertEqual(predictions.shape, (2, 64))
        self.assertIn(predictions.dtype.kind, "iu")
        for u, z, y in zip(*np.nonzero(counts)):
            self.assertEqual(predictions[u, z], y)

    def test_against_all_ordered_routes_and_all_candidate_types(self):
        winners = set()
        for seed in (0, 1, 2, 5, 8):
            rng = np.random.default_rng(seed)
            counts = np.zeros((3, 64, 3), dtype=np.int64)
            counts[:, list(map(code, ORDERS)), :] = rng.integers(0, 5, size=(3, 6, 3))
            counts[rng.random(size=counts.shape) < .35] = 0
            before = counts.copy()
            expected, index, table, routes = reference(counts)
            winners.add(index)
            vote = fit_vote(counts)
            self.assertIsInstance(vote.value, F)
            self.assertEqual(vote.value, expected)
            self.assertGreaterEqual(vote.value, vote.hard.value)
            self.assertEqual(vote.table.shape, (64,))
            self.assertIn(vote.table.dtype.kind, "iu")
            self.assertIn(vote.routes.dtype.kind, "iu")
            np.testing.assert_array_equal(vote.table, table)
            np.testing.assert_array_equal(vote.routes, routes)
            np.testing.assert_array_equal(counts, before)
            # Check the returned decisions independently of the training scorer.
            score = F(0)
            for person, predicted in zip(counts, vote.decisions(), strict=True):
                score += F(int(person[np.arange(64), predicted].sum()), 3*int(person.sum()))
            self.assertEqual(score, expected)
        self.assertEqual(winners, set(range(5)))

    def test_person_map_falls_back_to_equal_person_pool_for_unseen_codes(self):
        # Use the winning individual candidate from a strict-separation problem.
        # Person 1 has never seen (3,3,3). The other two people disagree there.
        counts = np.zeros((3, 64, 3), dtype=np.int64)
        for a, b, c in ORDERS:
            z = code((a, b, c))
            counts[0, z, int(a > b)] = 100
            counts[1, z, int(sum((a > b, b > c, c > a)) >= 2)] = 100
            counts[2, z, int(sum((a > b, b > c, c > a)) >= 2)] = 10000
        counts[1, 63, 2] = 10
        counts[2, 63, 1] = 20
        value, index, _, _ = reference(counts)
        self.assertEqual(index, 2)
        vote = fit_vote(counts)
        self.assertEqual(vote.value, value)
        self.assertEqual(vote.table[63], 2)
        self.assertEqual(vote.table[0], 0)  # unseen even in the pool

    def test_multiclass_plurality_and_least_label_tie_break(self):
        counts = np.ones((3, 64, 5), dtype=np.int16)
        vote = fit_vote(counts)
        labels = np.zeros(64, dtype=int)
        labels[list(map(code, ORDERS[:3]))] = [4, 1, 2]
        routes = np.array([[0, 1, 2], [1, 2, 2], [0, 0, 1]])
        probe = Vote(table=labels, routes=routes, value=vote.value, hard=vote.hard)
        np.testing.assert_array_equal(probe.decisions()[:, code((0, 1, 2))], [1, 2, 4])

    def test_hard_table_wins_ties_with_first_optimal_route(self):
        for people in range(2, 7):
            counts = np.zeros((people, 64, 2), dtype=np.int32)
            counts[:, 0, 1] = 2
            vote = fit_vote(counts)
            self.assertEqual(vote.value, vote.hard.value)
            self.assertEqual(vote.value, 1)
            np.testing.assert_array_equal(vote.table, vote.hard.table)
            np.testing.assert_array_equal(vote.routes, np.zeros((people, 3), dtype=int))

    def test_counts_beyond_uint64_total_and_invalid_profiles(self):
        big = 2**64-1
        counts = np.zeros((2, 64, 2), dtype=np.uint64)
        counts[0, 0] = [big-1, big]
        counts[1, 0] = [1, 1]
        vote = fit_vote(counts)
        self.assertEqual(vote.value, (F(big, 2*big-1)+F(1, 2))/2)
        self.assertGreater(vote.value, F(1, 2))
        self.assertEqual(vote.table[0], 1)
        for invalid in (np.ones((2, 64, 2)), counts[:1], counts[:, :63], -np.ones_like(counts, dtype=int)):
            with self.assertRaises(ValueError):
                fit_vote(invalid)
        counts[1] = 0
        with self.assertRaises(ValueError):
            fit_vote(counts)


if __name__ == "__main__":
    unittest.main()
