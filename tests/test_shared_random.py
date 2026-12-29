"""Direct finite-risk checks for shared_history/RANDOM_HISTORY.md.

No learner, alignment solver or probability helper is imported. Enumerate
contexts by their visible anchors, then group actual received query triples.
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import permutations
import unittest


ORDERS = tuple(permutations(range(3)))
# Literal canonical packets. The rare coordinate is last in the first
# anchor and in the middle in the second, and no two anchor orbits coincide.
ANCHORS = (("001", "020"), ("003", "101"), ("112", "131"),
           ("220", "212"), ("223", "303"))
FREE = tuple("".join(p) for rep in ("012", "013", "023") for p in permutations(rep))
COMMON = FREE + ("333",)
ACTIVE = (frozenset(("012", "021")), frozenset(("013", "103")),
          frozenset(("023", "320")))
MASKS = ("111", "000", "110", "101", "011")
FOUR = frozenset(MASKS[1:])
EVENTS = ((), (0,), (1,), (0, 1))


def target(mask, packet):
    return int(packet == "333" or any(
        bit == "1" and packet in states
        for bit, states in zip(mask, ACTIVE, strict=True)))


def reorder(packet, order):
    return "".join(packet[j] for j in order)


def contexts(which):
    # A key contains observed packets only, without person, orientation,
    # physical anchor name or count of visits.
    result = defaultdict(list)
    for u in range(len(MASKS)):
        for g in ORDERS:
            visible = tuple(sorted(reorder(ANCHORS[u][j], g) for j in which))
            result[visible].append((u, g))
    return result


def observation_law(compatible):
    law = defaultdict(Counter)
    for u, g in compatible:
        for packet in COMMON + ANCHORS[u]:
            law[reorder(packet, g)][target(MASKS[u], packet)] += 1
    return law


def errors(law, mask, g):
    inverse = tuple(g.index(j) for j in range(3))
    return sum(counts[1-target(mask, reorder(x, inverse))] for x, counts in law.items())


def four_rule(visible, compatible):
    # This selector may inspect only the visible key. The compatibility
    # list is a fixed lookup on that key. Never condition on the true pair.
    if not visible:
        return "000", ORDERS[0]
    u, g = min(compatible)
    mask = MASKS[u]
    if mask == "111":
        # A lone 020 leaves the swap of coordinates 0 and 2 unresolved.
        second = "".join(sorted(ANCHORS[0][1]))
        lone_second = len(visible) == 1 and "".join(sorted(visible[0])) == second
        mask = "101" if lone_second else "110"
    return mask, g


def count_mistakes(which):
    full, four, total = 0, 0, 0
    for visible, compatible in contexts(which).items():
        law = observation_law(compatible)
        mask, g = four_rule(visible, compatible)
        if mask not in FOUR:
            raise AssertionError("Unexpected fifth table")
        for counts in law.values():
            total += sum(counts.values())
            full += min(counts[0], counts[1])
        four += errors(law, mask, g)
    return F(full, total), F(four, total)


class TestRandomHistory(unittest.TestCase):
    def test_anchor_information_and_four_table_construction(self):
        self.assertEqual(len(set(COMMON)), 19)
        self.assertEqual(len({tuple(sorted(x)) for pair in ANCHORS for x in pair}), 10)
        keys = set()
        for which, size, aliases, bayes, four in (
                ((), 1, 30, 18, 18), ((0,), 15, 2, 12, 12),
                ((1,), 15, 2, 12, 12), ((0, 1), 30, 1, 0, 2)):
            grouped = contexts(which)
            self.assertEqual(len(grouped), size)
            self.assertEqual({len(v) for v in grouped.values()}, {aliases})
            self.assertTrue(keys.isdisjoint(grouped))
            keys.update(grouped)
            self.assertEqual(count_mistakes(which), (F(bayes, 105), F(four, 105)))

    def test_any_compatible_profile_on_the_good_training_event(self):
        for which in EVENTS[1:]:
            for compatible in contexts(which).values():
                law = observation_law(compatible)
                optimum = sum(min(c[0], c[1]) for c in law.values())
                for u, g in compatible:
                    self.assertEqual(errors(law, MASKS[u], g), optimum)
        law = observation_law(contexts(())[()])
        for mask in MASKS:
            for g in ORDERS:
                self.assertEqual(errors(law, mask, g), 6*(18 + 6*mask.count("1")))

    def test_history_probabilities_and_noisy_risks(self):
        # Independent recursion. Among 21 possible new rows, 19 have no
        # anchor. Each of the remaining two contributes one anchor type.
        weights = Counter({(): 1})
        for _ in range(128):
            step = Counter()
            for seen, count in weights.items():
                step[seen] += 19*count
                for j in range(2):
                    step[tuple(sorted(set(seen) | {j}))] += count
            weights = step
        self.assertEqual(sum(weights.values()), 21**128)
        a, b = F(20, 21)**128, F(19, 21)**128
        probs = [F(weights[s], 21**128) for s in EVENTS]
        self.assertEqual(probs, [b, a-b, a-b, 1-2*a+b])
        eta = F(1, 20)
        noisy = []
        for pos in (0, 1):
            clean_error = sum(F(weights[s], 21**128)*count_mistakes(s)[pos] for s in EVENTS)
            noisy.append((1-eta)*(1-clean_error) + eta*clean_error)
        full, four = noisy
        self.assertEqual(full, 1-eta-(1-2*eta)*(24*a-6*b)/105)
        self.assertEqual(four, 1-eta-(1-2*eta)*(2+20*a-4*b)/105)
        lower = 1-eta-(1-2*eta)*(24*a+12*b)/105
        self.assertGreater(lower-four, F(17, 1000))
        self.assertLess(full-lower, F(43, 100_000_000))


if __name__ == "__main__":
    unittest.main()
