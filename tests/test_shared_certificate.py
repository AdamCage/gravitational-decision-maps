from fractions import Fraction
import unittest
import numpy as np
from shared_history.certificate import law, bound, exact
from shared_history.check_medoid import accuracies, integrate
from shared_history.medoid import OrbitMedoidClassifier
from shared_history.estimator import OrbitVoteClassifier
from gdm_estimators.roster import PERMS, STATES


def fitted():
    x,y = law()
    return OrbitMedoidClassifier().fit(x.reshape(-1,3), y.ravel(), subjects=np.repeat(np.arange(5),21))


class Certificate(unittest.TestCase):
    def test_exact_oracles(self):
        self.assertEqual(exact(), ["593/700","629/700","641/700","653/700","19/20"])
        self.assertGreater(bound()["conditional"], float(Fraction(653,700)))
        self.assertGreater(bound()["train_success"], .9969)
        self.assertAlmostEqual(bound(m=1)["miss"], 1.)
        self.assertAlmostEqual(bound(10,4,0)["train_success"], 0.)
        for k in (0,-1,.3):
            with self.assertRaises(ValueError):
                bound(n=k)
        with self.assertRaises(ValueError):
            bound(eta=.5)

    def test_medoid_for_each_possible_observation(self):
        model = fitted()
        self.assertEqual(integrate(model), [108,72,72,0])
        x, y = law()
        for u in range(len(x)):
            for p in PERMS:
                for subset, expected in [([0],30),([1],2),([2],2),([1,2],1)]:
                    hist = x[u,subset][:,p]
                    self.assertEqual(len(model.compatible(hist)),expected)
                    if expected == 30:
                        target = (STATES == 3).all(axis=1).astype(int)
                        np.testing.assert_array_equal(model.decision_table(hist), target)
                    elif expected == 1:
                        np.testing.assert_array_equal(model.predict(x[u][:,p],history=hist),y[u])

    def test_medoid_is_hamming_medoid(self):
        model = fitted()
        rules = []
        for routes in model.routes_:
            for p in PERMS:
                table = model.table_.reshape(4,4,4)
                votes = np.stack([table[tuple(STATES[:,p][:,PERMS[r]].T)] for r in routes])
                rules.append((votes.sum(axis=0)>=2).astype(int))
        direct = np.array([[sum(row != col) for row in rules] for col in rules])
        np.testing.assert_array_equal(model.distances_,direct)
        x,_ = law()
        for h in (x[1,:1],x[0,1:2],x[2,1:3],x[3,2:4]):
            ok = model.compatible(h)
            winner = ok[np.argmin([sum(direct[j,ok]) for j in ok])]
            np.testing.assert_array_equal(model.decision_table(h),rules[winner])

    def test_fallback_when_history_is_impossible(self):
        bad = np.array([[0,0,0]])
        model = fitted()
        self.assertEqual(len(model.compatible(bad)),0)
        np.testing.assert_array_equal(model.route(bad),OrbitVoteClassifier.route(model,bad))

    def test_transition_vs_oracle(self):
        self.assertAlmostEqual(accuracies(1)["gap"],0.)
        self.assertGreater(accuracies(2)["gap"],0.)
        self.assertLess(accuracies(50)["gap_reveal"],0.)
        self.assertGreater(accuracies(51)["gap_reveal"],0.)
        self.assertAlmostEqual(accuracies(128)["bayes"],.9496010841742578)
        self.assertGreater(accuracies(128)["gap"],.017)


if __name__ == "__main__":
    unittest.main()
