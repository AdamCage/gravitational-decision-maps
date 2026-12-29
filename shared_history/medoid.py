"""Post-protocol variant. Select a medoid of compatible voting rules."""
import numpy as np
from sklearn.utils.validation import check_is_fitted
from gdm_estimators.roster import LOOKUP, codes
from .estimator import OrbitVoteClassifier


class OrbitMedoidClassifier(OrbitVoteClassifier):
    """Use the route minimizing total Hamming loss to support-compatible rules.

    Each candidate is counted once per (profile, permutation), including ties
    with identical decisions. All distances are computed from fitted rules
    before observing any test history. No extra predicted-label table is stored.
    Histories incompatible with every candidate revert to the base selector.
    """
    def fit(self, X, y, *, subjects):
        super().fit(X, y, subjects=subjects)
        index = LOOKUP[self.routes_][:, :, LOOKUP]  # profile, vote, assignment, packet
        x, y1, z = np.sort(self.table_[index], axis=1).transpose(1, 0, 2, 3)
        decisions = np.where(y1 == z, y1, x).reshape(-1, 64)
        self.distances_ = np.count_nonzero(decisions[:, None] != decisions[None, :],
                                           axis=2).astype("u1")
        return self

    def compatible(self, history):
        check_is_fitted(self, "distances_")
        observed = np.unique(codes(history))
        return np.flatnonzero((self.marginal_[:, LOOKUP[:, observed]] > 0).all(-1))

    def route(self, history):
        ok = self.compatible(history)
        if not len(ok):
            return super().route(history)
        sum_loss = self.distances_[np.ix_(ok, ok)].sum(axis=1)
        u, p = divmod(int(ok[sum_loss.argmin()]), len(LOOKUP))
        maps = LOOKUP[self.routes_[u]][:, LOOKUP[p]]
        return (maps[:, 6, None] == LOOKUP[None, :, 6]).argmax(-1)
