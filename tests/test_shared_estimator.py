"""Independent, synthetic checks of OrbitVote inference and the comparison pipeline."""
from fractions import Fraction as F
from itertools import permutations, product
import unittest

import numpy as np
from sklearn.exceptions import NotFittedError

from shared_history import compare, estimator
from shared_history.vote import fit_vote


ORDERS = tuple(permutations(range(3)))
PACKETS = np.array(list(product(range(4), repeat=3)))
ANCHORS = ((0, 1, 3), (0, 2, 3), (1, 2, 3))
CLASSES = np.array([5, 17, 101])
IDS = (3, 14, 33)


def encode(x):
    return 16*x[..., 0] + 4*x[..., 1] + x[..., 2]


def synthetic():
    # A unique anchor identifies each (profile, assignment). All other states
    # occur in all profiles, with deliberately conflicting non-contiguous labels.
    x, y, groups, histories = [], [], [], []
    for i, anchor in enumerate(ANCHORS):
        for a, b, c in ORDERS:
            label = (a > b, sum((a > b, b > c, c > a)) >= 2, b > c)[i]
            reps = 2+i
            x += [(a, b, c)]*reps
            y += [CLASSES[int(label)]]*reps
            groups += [IDS[i]]*reps
        x += [anchor]*3
        y += [CLASSES[2]]*3
        groups += [IDS[i]]*3
        histories.append(np.array([anchor, anchor, ORDERS[2], ORDERS[3], ORDERS[0]]))
    return np.array(x), np.array(y), np.array(groups), histories


def direct_weights(mass, history):
    """Sequential categorical prediction with quarter counts. No gamma functions."""
    weights = []
    matches = []
    for row in mass:
        n = int(row.sum())
        for order in ORDERS:
            seen = np.zeros(64, dtype=int)
            probability = F(1)
            covered = True
            for i, z in enumerate(encode(history[:, order])):
                probability *= F(4*int(row[z]+seen[z])+1, 4*(n+i)+64)
                seen[z] += 1
                covered = covered and row[z] > 0
            weights.append(probability)
            matches.append(covered)
    if any(matches):
        weights = [w if ok else F(0) for w, ok in zip(weights, matches, strict=True)]
    total = sum(weights)
    return np.array([float(w/total) for w in weights]).reshape(len(mass), 6)


def direct_controls(counts, history):
    """Push each received triple through every orientation, without lookup tables."""
    mass = counts.sum(axis=2)
    weights = direct_weights(mass, history)
    pooled = sum(row/row.sum() for row in counts)/len(counts)
    # Pooled joint law with a 1% independent prior, conditioned on the packet.
    base = 6400*pooled + pooled.sum(axis=0)
    base /= base.sum(axis=1, keepdims=True)
    by_person = (counts + 2*base) / (mass[:, :, None] + 2)
    u, r = np.unravel_index(weights.round(13).argmax(), weights.shape)
    aligned = encode(PACKETS[:, ORDERS[r]])
    joint = np.zeros_like(base)
    for person in range(len(counts)):
        for j, order in enumerate(ORDERS):
            z = encode(PACKETS[:, order])
            seen = np.bincount(encode(history[:, order]), minlength=64)
            posterior = mass[person]+seen+.25
            posterior = posterior/posterior.sum()
            joint += weights[person, j] * posterior[z, None] * by_person[person, z]
    def decide(a):
        return CLASSES[a.round(13).argmax(axis=1)]
    return dict(pooled=decide(base[aligned]), personal=decide(by_person[u, aligned]),
                mixture=decide(joint))


class TestSharedEstimator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        x, y, groups, histories = synthetic()
        cls.inputs = x, y, groups, histories
        counts = np.zeros((3, 64, 3), dtype=int)
        for z, label, user in zip(encode(x), y, groups, strict=True):
            counts[IDS.index(user), z, list(CLASSES).index(label)] += 1
        cls.counts = counts
        cls.vote = fit_vote(counts)
        cls.model = estimator.OrbitVoteClassifier().fit(x, y, subjects=groups)
        cls.output = compare.predict(x, y, groups, histories)

    def test_unique_match_all_assignments_and_all_canonical_packets(self):
        output = self.output
        self.assertEqual(output["pred"].shape, (3, 6, 10, 64))
        self.assertTrue(np.isin(output["pred"], CLASSES).all())
        np.testing.assert_array_equal(output["routes"], self.vote.routes)
        np.testing.assert_array_equal(output["table"], CLASSES[self.vote.table])
        np.testing.assert_array_equal(output["fit"], [float(self.vote.value), float(self.vote.hard.value)])
        np.testing.assert_array_equal(self.model.classes_, CLASSES)
        self.assertEqual(self.model.training_accuracy_, self.vote.value)
        self.assertEqual(self.model.hard_training_accuracy_, self.vote.hard.value)
        for i, history in enumerate(self.inputs[-1]):
            expected = CLASSES[self.vote.decisions()[i]]
            hard = self.vote.hard
            hard_target = CLASSES[hard.table[encode(PACKETS[:, ORDERS[hard.perms[i]]])]]
            for j, g in enumerate(ORDERS):
                h, x = history[:, g], PACKETS[:, g]
                weights = estimator.routing(self.model.marginal_, h)
                self.assertEqual(np.count_nonzero(weights), 1)
                self.assertEqual(weights[i, ORDERS.index(tuple(np.argsort(g)))], 1)
                for k, r in enumerate(self.model.route(h)):
                    # Compose the two actions on actual triples. In particular,
                    # swapping a 3-cycle with its inverse cannot pass this test.
                    np.testing.assert_array_equal(x[:, ORDERS[r]], PACKETS[:, ORDERS[self.vote.routes[i, k]]])
                np.testing.assert_array_equal(self.model.predict(x, history=h), expected)
                np.testing.assert_array_equal(self.model.decision_table(h)[encode(x)], expected)
                predicted = dict(zip(compare.METHODS, output["pred"][i, j], strict=True))
                for key in ("vote", "true_vote"):
                    np.testing.assert_array_equal(predicted[key][encode(x)], expected)
                np.testing.assert_array_equal(predicted["hard"][encode(x)], hard_target)
                np.testing.assert_array_equal(predicted["personal"], predicted["true_personal"])
                np.testing.assert_array_equal(predicted["mixture"], predicted["personal"])

    def test_partial_support_and_ambiguous_match_against_sequential_likelihood(self):
        mass = self.counts.sum(axis=-1)
        partial = np.array([[0, 0, 0], [0, 2, 3], [0, 0, 1], [0, 0, 0]])
        # Removing the unseen codes leaves an unambiguous exact match. With
        # them no profile covers the history, so all 18 hypotheses must remain.
        for g in ORDERS:
            weights = estimator.routing(mass, partial[:, g])
            self.assertTrue((weights > 0).all())
            self.assertAlmostEqual(weights.sum(), 1.)
            np.testing.assert_allclose(weights, direct_weights(mass, partial[:, g]), atol=1e-13)
            anchor = partial[1:2, g]
            self.assertEqual(np.count_nonzero(estimator.routing(mass, anchor)), 1)
        # One distinct profile fits under two orientations, a second under one.
        ambiguous = mass.copy()
        ambiguous[0, encode(np.array([1, 0, 3]))] += 1
        ambiguous[1, encode(np.array([3, 1, 0]))] += 4
        h = np.array([ANCHORS[0]]*3)
        w = estimator.routing(ambiguous, h)
        self.assertEqual(np.count_nonzero(w), 3)
        np.testing.assert_allclose(w, direct_weights(ambiguous, h), atol=1e-13)
        self.assertEqual(estimator.select(np.full((3, 6), 1/18)), (0, 0))

    def test_controls_under_incomplete_coverage_and_no_cohort_index_access(self):
        x, y, groups, _ = self.inputs
        partial = np.array([[0, 0, 0], [0, 2, 3], [0, 0, 1], [0, 0, 0]])
        # Feed the exact same received history through different generating
        # indices AND assignments, pre-permuting its slots to cancel each g.
        origins = (ORDERS[0], ORDERS[3], ORDERS[4])
        histories = [partial[:, np.argsort(g)] for g in origins]
        pred = compare.predict(x, y, groups, histories)["pred"]
        self.assertEqual(compare.METHODS[:8], ("vote", "hard", "pooled", "personal", "mixture",
                                               "roster", "forest", "blind"))
        tables = np.stack([pred[i, ORDERS.index(g)] for i, g in enumerate(origins)])
        for observed in tables[1:]:
            np.testing.assert_array_equal(observed[:8], tables[0, :8])
        # Ensure the experiment actually distinguishes the privileged diagnostics.
        self.assertTrue(np.any(tables[1:, 8:] != tables[0, 8:]))
        for j, g in enumerate(ORDERS):
            expected = direct_controls(self.counts, partial[:, g])
            for key, labels in expected.items():
                np.testing.assert_array_equal(pred[0, j, compare.METHODS.index(key)], labels)
        blind = compare.METHODS.index("blind")
        np.testing.assert_array_equal(pred[:, :, blind], self.output["pred"][:, :, blind])

    def test_history_row_order_repetition_and_query_batch_independence(self):
        x, y, groups, histories = self.inputs
        repeated = compare.predict(x, y, groups, [h[::-1] for h in histories])
        for k, a in self.output.items():
            np.testing.assert_array_equal(a, repeated[k])
        model = self.model
        before = model.table_.copy(), model.routes_.copy(), model.marginal_.copy()
        indices = [16, 0, 16, 20, 7, 63, 2, 32, 7]
        for h in histories:
            target = model.predict(PACKETS, history=h)
            model.predict(PACKETS[::-1], history=histories[-1][:, [2, 0, 1]])
            np.testing.assert_array_equal(model.predict(PACKETS[indices], history=h[::-1]), target[indices])
            for i in indices:
                self.assertEqual(model.predict(PACKETS[i:i+1], history=h)[0], target[i])
        for saved, current in zip(before, (model.table_, model.routes_, model.marginal_), strict=True):
            np.testing.assert_array_equal(saved, current)

    def test_training_order_and_relabelled_profiles_preserving_sorted_order(self):
        x, y, groups, histories = self.inputs
        old = self.model
        shuffled = np.random.default_rng(4331).permutation(len(y))
        new = estimator.OrbitVoteClassifier().fit(x[shuffled], y[shuffled],
                                                  subjects=groups[shuffled]*10+7)
        for h in histories:
            np.testing.assert_array_equal(old.decision_table(h), new.decision_table(h))
        # The forest samples synthetic training contexts by row index. Its
        # bootstrap inputs after reordering training rows need not be identical.
        reverse = compare.predict(x[::-1], y[::-1], groups[::-1], histories)
        for j, name in enumerate(compare.METHODS):
            if name != "forest":
                np.testing.assert_array_equal(reverse["pred"][:, :, j], self.output["pred"][:, :, j])

    def test_multiclass_plurality_and_minimum_class_tie(self):
        x, y, groups, histories = self.inputs
        model = estimator.OrbitVoteClassifier().fit(x, y, subjects=groups)
        # Force three distinct votes, then a repeated larger label.
        model.table_[encode(np.array(ORDERS[:3]))] = [2, 0, 1]
        for routes, answer in [([0, 1, 2], 5), ([0, 0, 1], 101), ([1, 2, 2], 17)]:
            model.routes_[0] = routes
            for g in ORDERS:
                result = model.predict(np.array([g]), history=histories[0][:, g])
                self.assertEqual(result[0], answer)

    def test_invalid_inputs_and_history_is_required(self):
        x, y, groups, histories = self.inputs
        with self.assertRaises(NotFittedError):
            estimator.OrbitVoteClassifier().route(histories[0])
        with self.assertRaises(TypeError):
            self.model.predict(PACKETS)
        with self.assertRaises(TypeError):
            self.model.predict(PACKETS, history=histories[0], subjects=groups)
        for bad in (PACKETS[:0], PACKETS[:, :2], PACKETS.astype(float), PACKETS-1, PACKETS+1):
            with self.assertRaises(ValueError):
                self.model.route(bad)
            with self.assertRaises(ValueError):
                self.model.predict(bad, history=histories[0])
        with self.assertRaises(ValueError):
            compare.predict(x, y, groups, histories[:-1])


if __name__ == "__main__":
    unittest.main()
