"""Offline synthetic checks for the local encoder and anonymous-packet receiver."""
from itertools import permutations, product
import unittest

import numpy as np
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from gdm_estimators import packet, roster


eq = np.testing.assert_array_equal
close = np.testing.assert_allclose

# Independent enumeration. A hypothesis takes a *received* triple and puts
# its slots back into physical site order. A forward three-cycle needs its inverse.
TRIPLES = list(product(range(4), repeat=3))
ORDERS = list(permutations(range(3)))
OPTIONS = list(product((0., .45, .85), (12., 48., 192.)))
REORDER = np.array([[TRIPLES.index(tuple(row[j] for j in p)) for row in TRIPLES]
                    for p in ORDERS])


def _sample():
    rng = np.random.default_rng(1284)
    people = np.repeat([91, 4, 17, 22], [8, 12, 15, 21])
    support = np.array([[0, 0, 3], [0, 2, 1], [1, 0, 3], [0, 1, 3],
                        [1, 2, 3], [1, 3, 0], [3, 0, 0], [2, 2, 0], [3, 1, 2]])
    x = support[rng.integers(len(support), size=len(people))]
    y = rng.choice([8, 25, 3], size=len(people), p=[.3, .25, .45])
    return x, y, people


def _counts(x, y, people):
    who = sorted(set(people))
    labels = sorted(set(y))
    result = np.zeros((len(who), 64, len(labels)), dtype=int)
    for row, label, person in zip(x, y, people, strict=True):
        result[who.index(person), TRIPLES.index(tuple(row)), labels.index(label)] += 1
    return result


def _profiles(counts, mix):
    laws = np.array([group / group.sum() for group in counts])
    mean = sum(laws) / len(laws)
    if mix == 0:
        laws = [mean]
    return np.array([.995 * (mean + mix * (p - mean)) + .005 * mean.sum(0) / 64
                     for p in laws])


def _weights(laws, h, temperature):
    if h is None:
        return np.ones((len(laws), 6)) / (len(laws) * 6)
    # Compute affinity directly in received coordinates, without inverting
    # a code table or calling the vectorized production posterior.
    h = h / h.sum()
    affinity = np.array([[np.sqrt(law[order].sum(1) * h).sum() for order in REORDER]
                         for law in laws])
    values = np.exp(temperature * (affinity - np.max(affinity)))
    return values / np.sum(values)


def _table(laws, weights):
    total = sum(weight * law[order] for law, row in zip(laws, weights, strict=True)
                for order, weight in zip(REORDER, row, strict=True))
    return total / total.sum(1, keepdims=True)


def _cv(counts, *, remove_query):
    """Rebuild the history for each individual query, including repeated packets."""
    scores = []
    for i, held in enumerate(counts):
        train = np.delete(counts, i, 0)
        query = [(z, label) for z, row in enumerate(held)
                 for label, n in enumerate(row) for _ in range(n)]
        group_scores = []
        for mix, temperature in OPTIONS:
            laws = _profiles(train, mix)
            correct = 0
            for j, (z, label) in enumerate(query):
                refs = [code for k, (code, _) in enumerate(query) if k != j or not remove_query]
                weights = _weights(laws, np.bincount(refs, minlength=64), temperature)
                correct += int(_table(laws, weights)[z].argmax() == label)
            group_scores.append(correct / len(query))
        scores.append(group_scores)
    return np.mean(scores, axis=0)


def _objective(counts, mode):
    """Average accuracy and 1 minus the unscaled multiclass Brier loss."""
    values = []
    for i, held in enumerate(counts):
        laws = _profiles(np.delete(counts, i, 0), 0)
        if mode == "aligned":
            prob = laws[0] / laws[0].sum(1, keepdims=True)
        else:
            h = None if mode == "unordered" else held.sum(1)
            prob = _table(laws, _weights(laws, h, 48.))
        score = 0.
        for z, y in zip(*held.nonzero(), strict=True):
            loss = np.sum((prob[z] - np.eye(held.shape[1])[y])**2)
            score += held[z, y] * (.4 * (y == prob[z].argmax()) + .6 * (1. - loss))
        values.append(score / held.sum())
    return np.mean(values)


class TestLocalFeatures(unittest.TestCase):
    def test_feature_definitions_against_one_window(self):
        rng = np.random.default_rng(491)
        x = rng.normal(size=(17, 3)) + [9., -2., 4.]
        amplitude = np.array([np.sqrt(v @ v) for v in x])
        center = x - x.mean(0)
        rms = np.linalg.norm(center) / np.sqrt(len(x))
        step = np.linalg.norm(np.diff(x, axis=0)) / np.sqrt(len(x) - 1)
        gram = np.linalg.svd(center, compute_uv=False)[::-1]**2 / len(x)
        # A direct DFT over nonzero frequencies checks the feature order
        # and the zero-based index of the highest-power non-DC bin.
        freqs = np.arange(1, 1 + len(x) // 2)
        basis = np.exp(-2j * np.pi * np.outer(freqs, np.arange(len(x))) / len(x))
        power = np.linalg.norm(basis @ center, axis=1)**2
        share = power / (power.sum() + 1e-12)
        expected = [rms, step, amplitude.std(), power.argmax(), amplitude.mean(),
                    amplitude.max(), amplitude.min(), step / (rms + 1e-6),
                    share.max(), share[:5].sum(), *gram, gram[-1] / (gram.sum() + 1e-10),
                    *x.mean(0), *x.std(0), *x.max(0), *x.min(0)]
        got = packet.features(x[None, None])
        self.assertEqual(got.shape, (1, 1, 26))
        close(got[0, 0], expected, atol=1e-12)
        eq(packet.features(np.zeros((1, 1, 8, 3))), np.zeros((1, 1, 26)))

    def test_per_record_per_site_and_rotation(self):
        rng = np.random.default_rng(8170)
        signals = rng.normal(size=(3, 5, 24, 3))
        before = signals.copy()
        f = packet.features(signals)
        eq(before, signals)
        for i, j in product(range(3), range(5)):
            close(packet.features(signals[i:i+1, j:j+1])[0, 0], f[j, i], atol=1e-13)
        altered = signals.copy()
        altered[1, 2] += 50
        keep = np.ones(f.shape[:2], dtype=bool)
        keep[2, 1] = False
        eq(packet.features(altered)[keep], f[keep])
        rotation = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        rotated = packet.features(signals @ rotation)
        close(rotated[..., :14], f[..., :14], atol=1e-12)
        self.assertFalse(np.allclose(rotated[..., 14:], f[..., 14:]))

    def test_reject_bad_signals(self):
        for x in (np.empty((1, 0, 8, 3)), np.zeros((3, 10, 3)), np.zeros((3, 4, 8, 2)),
                  np.zeros((3, 2, 7, 3)), *(np.full((1, 1, 8, 3), v)
                                           for v in (np.inf, np.nan, -1_000_001))):
            with self.assertRaises(ValueError):
                packet.features(x)


class TestSharedEncoder(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(844)
        self.people = np.repeat([45, 28, 16, 18], 21)
        self.y = rng.choice([1, 6, 9], size=len(self.people))
        self.x = rng.normal(size=(len(self.people), 3, 6))
        self.x[:, :, 0] += self.y[:, None] / 3.
        self.encoder = packet.PacketEncoder(leaves=7, passes=2, starts=2)

    def test_one_sender_equals_all_and_leaf_map(self):
        enc = self.encoder.fit(self.x, self.y, subjects=self.people)
        self.assertEqual(enc.tree_.n_features_in_, self.x.shape[-1])
        self.assertEqual(enc.tree_.tree_.n_node_samples[0], 3 * len(self.x))
        z = enc.transform(self.x)
        self.assertTrue(np.isin(z, np.arange(4)).all())
        self.assertGreater(len(np.unique(z)), 1)
        symbols = dict(zip(enc.leaf_ids_, enc.symbols_, strict=True))
        for site in range(3):
            eq(enc.transform(self.x[:, site]), z[:, site])
            eq([symbols[i] for i in enc.tree_.apply(self.x[:, site])], z[:, site])
        for p in ORDERS:
            eq(enc.transform(self.x[::-1, p]), z[::-1, p])
        copy = clone(enc).fit(self.x, self.y, subjects=self.people)
        eq(copy.transform(self.x), z)
        rx = enc.receiver(self.x, self.y, subjects=self.people)
        other = roster.RosterClassifier().fit(z, self.y, subjects=self.people)
        close(rx.atlas_, other.atlas_)
        eq(rx.validation_accuracy_, other.validation_accuracy_)

    def test_training_objective_including_missing_inner_classes(self):
        counts = _counts(*_sample())
        counts = np.pad(counts, ((0, 0), (0, 0), (0, 1)))
        counts[0, 3, -1] = 4
        for mode in ("aligned", "unordered", "anonymous"):
            options = dict(aligned=mode == "aligned", unordered=mode == "unordered")
            self.assertAlmostEqual(packet._score(counts, **options), _objective(counts, mode))
            enc = clone(self.encoder).set_params(**options).fit(self.x, self.y, subjects=self.people)
            observed = _counts(enc.transform(self.x), self.y, self.people)
            self.assertAlmostEqual(enc.training_objective_, _objective(observed, mode))

    def test_constant_tree_and_bad_inputs(self):
        with self.assertRaises(NotFittedError):
            self.encoder.transform(self.x)
        constant = np.ones_like(self.x)
        enc = self.encoder.fit(constant, self.y, subjects=self.people)
        eq(enc.transform(self.x), np.zeros(self.x.shape[:2], dtype=int))
        for bad in (self.x[0, 0], self.x[:, :2], self.x[:0], self.x[:, :, :-1], self.x * np.nan):
            with self.assertRaises(ValueError):
                enc.transform(bad)
        for option in (dict(starts=0), dict(leaves=3), dict(passes=True),
                       dict(leaves=4.), dict(aligned=True, unordered=True)):
            with self.assertRaises(ValueError):
                clone(enc).set_params(**option).fit(self.x, self.y, subjects=self.people)
        x, y, u = self.x, self.y, self.people
        for a, b, c in ((x[:, 0], y, u), (x[:, :2], y, u), (x * np.nan, y, u),
                        (x, y[:-1], u), (x, y * 0, u), (x, y, u * 0), (x, y, u.astype(float))):
            with self.assertRaises(ValueError):
                enc.fit(a, b, subjects=c)


class TestReceiver(unittest.TestCase):
    def setUp(self):
        self.x, self.y, self.people = _sample()
        self.counts = _counts(self.x, self.y, self.people)
        self.h = self.x[::3].copy()
        self.rx = roster.RosterClassifier(mix=.45, temperature=48.).fit(
            self.x, self.y, subjects=self.people)

    def test_all_codes_group_actions_and_orbits(self):
        eq(roster.STATES, TRIPLES)
        eq(roster.PERMS, ORDERS)
        eq(roster.codes(TRIPLES), np.arange(64))
        eq(roster.LOOKUP, REORDER)
        eq(roster.ORBIT, [TRIPLES.index(tuple(sorted(row))) for row in TRIPLES])
        self.assertEqual(len(set(roster.ORBIT)), 20)
        for i, p in enumerate(ORDERS):
            undo = ORDERS.index(tuple(p.index(k) for k in range(3)))
            eq(roster.INVERSE[i], REORDER[undo])
            eq(roster.INVERSE[i, REORDER[i]], np.arange(64))
            eq(roster.ORBIT[REORDER[i]], roster.ORBIT)

    def test_inverse_required_for_each_forward_cycle(self):
        # A single distinct-symbol anchor identifies all six slots uniquely.
        anchor = np.array([[0, 3, 1]] * 4)
        rx = roster.RosterClassifier(mix=0, temperature=1e6).fit(
            anchor, [1, 2, 1, 2], subjects=[1, 1, 2, 2])
        for p in ORDERS:
            observed = anchor[:, p]
            row = rx.distribution(observed)[0]
            winner = row.argmax()
            self.assertEqual(row[winner], 1.)
            self.assertEqual(ORDERS[winner], tuple(p.index(k) for k in range(3)))
            eq(observed[:, ORDERS[winner]], anchor)

    def test_person_masses_and_joint_table_by_enumeration(self):
        counts, classes, people = roster.frequencies(self.x, self.y, self.people)
        eq(counts, self.counts)
        eq(classes, [3, 8, 25])
        eq(people, [4, 17, 22, 91])
        eq(self.rx.classes_, classes)
        self.assertEqual(self.rx.n_subjects_, 4)
        self.assertIsNone(self.rx.validation_accuracy_)
        for mix in (0., .45, .85):
            laws = _profiles(self.counts, mix)
            close(roster.atoms(counts, mix), laws, atol=1e-14)
            close(laws.sum(axis=(1, 2)), 1., atol=1e-14)
            self.assertTrue((laws > 0).all())
        h = np.array([sum(tuple(row) == t for row in self.h) for t in TRIPLES])
        laws = _profiles(self.counts, .45)
        weights = _weights(laws, h, 48.)
        expected = _table(laws, weights)
        close(self.rx.distribution(self.h), weights, atol=1e-13)
        close(self.rx.table(self.h), expected, atol=1e-13)
        close(self.rx.predict_proba(TRIPLES, history=self.h), expected, atol=1e-13)
        close(expected.sum(1), np.ones(64), atol=1e-13)
        eq(self.rx.predict(TRIPLES, history=self.h), classes[expected.round(13).argmax(1)])
        # A weighted average of class conditionals would omit the evidence
        # supplied by the query. Verify that this fixture detects that error.
        conditionals = laws / laws.sum(2, keepdims=True)
        self.assertGreater(np.max(abs(expected - _table(conditionals, weights))), 1e-3)

    def test_common_permutation_history_and_query_independence(self):
        rx, q, h = self.rx, np.array(TRIPLES), self.h
        base = rx.predict_proba(q, history=h)
        labels = rx.predict(q, history=h)
        for p in ORDERS:
            close(rx.predict_proba(q[:, p], history=h[:, p]), base, atol=1e-13)
            eq(rx.predict(q[:, p], history=h[:, p]), labels)
        # Reordering one side alone can and should matter.
        different = rx.predict_proba(q[:, (1, 2, 0)], history=h)
        self.assertGreater(np.max(abs(different - base)), 1e-3)
        close(rx.table(h[::-1]), base, atol=1e-13)
        close(rx.table(np.repeat(h, 7, axis=0)), base, atol=1e-13)
        # Queries cannot contribute to each other's histories.
        for i in range(len(q)):
            close(rx.predict_proba(q[i:i+1], history=h)[0], base[i], atol=1e-13)
        close(rx.predict_proba(q[::-1], history=h), base[::-1], atol=1e-13)
        with self.assertRaises(TypeError):
            rx.predict(q, history=h, subjects=self.people)
        with self.assertRaises(TypeError):
            rx.predict(q, history=h, y=self.y)

    def test_no_history_zero_temperature_repeated_symbols_and_ties(self):
        rx = self.rx
        close(rx.distribution(), np.full((4, 6), 1 / 24))
        table = rx.table()
        close(table, _table(rx.atlas_, np.full((4, 6), 1 / 24)), atol=1e-13)
        for order in REORDER:
            close(table[order], table, atol=1e-13)
        zero = clone(rx).set_params(temperature=0).fit(self.x, self.y, subjects=self.people)
        close(zero.table(self.h), table, atol=1e-13)
        tie = roster.RosterClassifier().fit([[0, 0, 0]] * 6, [11, 5] * 3,
                                            subjects=[2, 2, 1, 1, 9, 9])
        close(tie.table([[3, 3, 3]]), np.full((64, 2), .5))
        eq(tie.predict(TRIPLES), [5] * 64)
        self.assertEqual((tie.mix_, tie.temperature_), OPTIONS[0])

    def test_all_nine_candidate_scores_remove_only_the_query(self):
        self.assertEqual(tuple(OPTIONS), roster.CANDIDATES)
        expected = _cv(self.counts, remove_query=True)
        leaked = _cv(self.counts, remove_query=False)
        self.assertGreater(np.max(abs(expected - leaked)), .01)
        rx = roster.RosterClassifier().fit(self.x, self.y, subjects=self.people)
        close(rx.validation_accuracy_, expected, atol=1e-13)
        self.assertEqual((rx.mix_, rx.temperature_), OPTIONS[expected.argmax()])
        close(rx.atlas_, _profiles(self.counts, rx.mix_), atol=1e-13)

    def test_invalid_symbols_profiles_hyperparameters(self):
        empty = np.empty((0, 3), dtype=int)
        eq(roster.codes(empty, empty=True), [])
        for x in (empty, [[0, 1]], [[0, 1, 2, 3]], [[-1, 0, 2]], [[0, 4, 0]],
                  [[1., 2., 3.]], [1, 2, 0], [[True, False, True]]):
            with self.assertRaises(ValueError):
                self.rx.predict(x)
            with self.assertRaises(ValueError):
                self.rx.distribution(x)
        with self.assertRaises(NotFittedError):
            roster.RosterClassifier().distribution(self.h)
        with self.assertRaises(ValueError):
            roster.atoms(np.zeros((3, 64, 2)), .45)
        x, y, u = self.x, self.y, self.people
        for labels, people in ((y[1:], u), (y, u[1:]), (y * 0, u), (y, u * 0),
                               (-y, u), (y.astype(float), u), (y, u.astype(float))):
            with self.assertRaises(ValueError):
                clone(self.rx).fit(x, labels, subjects=people)
        for w, t in ((None, 48), (.85, None), (1., 1), (-.1, 1), (0., -1),
                     (0., np.inf), (0., 1e6 + 1), (np.nan, 0), (False, 1)):
            with self.assertRaises(ValueError):
                roster.RosterClassifier(mix=w, temperature=t).fit(x, y, subjects=u)
        # Two profiles suffice with fixed parameters. Automatic selection
        # additionally requires a third person and nonempty residual histories.
        clone(self.rx).fit(x[:20], y[:20], subjects=u[:20])
        for n in (20, 21):
            with self.assertRaises(ValueError):
                roster.RosterClassifier().fit(x[:n], y[:n], subjects=u[:n])


class TestPredictionBoundary(unittest.TestCase):
    def test_synthetic_fold_no_test_labels_no_timestamps_no_overlap(self):
        from placement_study import study

        class RestrictedLabels:
            def __init__(self, allowed):
                self.allowed = allowed

            def __getitem__(self, rows):
                eq(rows, self.allowed)
                return rows % 3

        class Synthetic(dict):
            def __getitem__(self, name):
                if name not in ("subjects", "signals", "y"):
                    raise AssertionError(f"Forbidden input {name}")
                return super().__getitem__(name)

        rng = np.random.default_rng(952)
        people = np.repeat(np.arange(1, 9), 141)
        signals = rng.normal(size=(3, len(people), 8, 3))
        for fold in (0, 1):
            allowed = np.flatnonzero((people <= 4) == (fold == 0))
            data = Synthetic(subjects=people, signals=signals, y=RestrictedLabels(allowed))
            (x, y, u, test), parts = study.training(data, "mhealth", fold)
            eq(u, people[allowed])
            eq(y, allowed % 3)
            close(x, packet.features(signals[:, allowed]), atol=1e-13)
            self.assertFalse(set(u).intersection(test))
            self.assertEqual(set(u).union(test), set(people))
            for person, h, q, prefix, suffix in parts:
                indices = np.flatnonzero(people == person)
                self.assertEqual(len(h), 64)
                self.assertEqual(len(prefix), 64)
                eq(np.sort(np.r_[h, q]), indices)
                eq(np.r_[prefix, suffix], indices)
                for actual, idx in zip(test[person], (h, q, prefix, suffix), strict=True):
                    close(actual, packet.features(signals[:, idx]), atol=1e-13)
