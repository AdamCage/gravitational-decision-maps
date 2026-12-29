"""A three-vote classifier for anonymous streams from enrolled profiles."""
import numpy as np
from scipy.special import gammaln, softmax
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted

from gdm_estimators.roster import LOOKUP, STATES, codes, frequencies
from .vote import fit_vote


def routing(marginal, history):
    """Weights over (profile, received-to-canonical permutation).

    A complete support match, when available, gates the smoothed likelihood.
    The selector never reads the query. A posterior over a fitted working model
    need not describe the true probability of a hardware assignment.
    """
    hist = np.bincount(codes(history), minlength=64)
    alpha = marginal + .25
    # For p mapping received x to canonical LOOKUP[p,x], predict received symbols.
    a = alpha[:, LOOKUP]
    n = alpha.sum(-1, keepdims=True)
    score = ((gammaln(a + hist) - gammaln(a)).sum(-1)
             + gammaln(n) - gammaln(n + hist.sum()))
    matched = ~((marginal[:, LOOKUP] == 0) & (hist > 0)).any(-1)
    if matched.any():
        score[~matched] = -np.inf
    return softmax(score)


def select(weights):
    """Deterministic MAP with row-major tie breaking after roundoff."""
    return np.unravel_index(weights.round(13).argmax(), weights.shape)


class OrbitVoteClassifier(ClassifierMixin, BaseEstimator):
    """One common 64-entry label table with three learned routes per profile.

    Fit on canonical packets with integer activity labels and group IDs. Supply
    a disjoint, unlabeled calibration history with the same unknown profile and
    slot assignment as every query in a call. No ordering of history rows is used.
    """
    def fit(self, X, y, *, subjects):
        counts, classes, ids = frequencies(X, y, subjects)
        vote = fit_vote(counts)
        self.classes_ = classes
        self.n_features_in_ = 3
        self.n_profiles_ = len(ids)
        self.marginal_ = counts.sum(axis=2)
        self.table_ = vote.table.copy()
        self.routes_ = vote.routes.copy()
        self.training_accuracy_ = vote.value
        self.hard_training_accuracy_ = vote.hard.value
        return self

    def route(self, history):
        """Return the three effective permutations as indices in PERMS."""
        check_is_fitted(self, "routes_")
        u, p = select(routing(self.marginal_, history))
        maps = LOOKUP[self.routes_[u]][:, LOOKUP[p]]
        # Equality on the distinct-symbol packet 012 identifies a permutation.
        return (maps[:, 6, None] == LOOKUP[None, :, 6]).argmax(-1)

    def predict(self, X, *, history):
        """Plurality with the smallest label winning a three-way tie."""
        indices = self.route(history)
        a, b, c = self.table_[LOOKUP[indices][:, codes(X)]]
        voted = np.where((a == b) | (a == c), a,
                         np.where(b == c, b, np.minimum(np.minimum(a, b), c)))
        return self.classes_[voted]

    def decision_table(self, history):
        return self.predict(STATES, history=history)
