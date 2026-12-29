"""Receivers see identical enrollment, anonymous history, and query fields."""
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from gdm_estimators.roster import (PERMS, STATES, LOOKUP, RosterClassifier, codes,
                                   frequencies, histogram)
from .ceiling import solve
from .estimator import OrbitVoteClassifier, routing, select

METHODS = ("vote", "hard", "pooled", "personal", "mixture", "roster", "forest",
           "blind", "true_vote", "true_personal")


def _forest(x, y, groups):
    rng = np.random.default_rng(134209)
    a, b = [], []
    for user in np.unique(groups):
        rows = np.flatnonzero(groups == user)
        for _ in range(3):
            order = rng.permutation(rows)
            m = min(64, len(rows)//2)
            for p in PERMS:
                h = histogram(x[order[:m]][:, p])
                q = x[order[m:]][:, p]
                a.append(np.column_stack((q, np.broadcast_to(h, (len(q), 64)))))
                b.append(y[order[m:]])
    forest = ExtraTreesClassifier(n_estimators=96, min_samples_leaf=4, max_features=.55,
                                  random_state=166853, n_jobs=1)
    return forest.fit(np.vstack(a), np.concatenate(b))


def predict(x, y, groups, histories):
    """Output [profile, assignment, method, observed code] and learned routes.

    The first eight receivers never see the generating profile or assignment.
    Only the last two diagnostics use those indices. Neither evaluations nor
    query distributions are needed to materialize these tables.
    """
    counts, classes, ids = frequencies(x, y, groups)
    if len(ids) != len(histories):
        raise ValueError("Need one history per enrolled profile in sorted order")
    vote = OrbitVoteClassifier().fit(x, y, subjects=groups)
    hard = solve(counts)
    roster = RosterClassifier().fit(x, y, subjects=groups)
    forest = _forest(x, y, groups)
    mass = counts.sum(-1)
    pooled = (counts / counts.sum((1, 2), keepdims=True)).mean(0)
    prior = pooled.sum(0)
    base = pooled + prior[None, :] / 6400.
    base /= base.sum(-1, keepdims=True)
    conditional = (counts + 2 * base) / (mass[..., None] + 2)
    personal = classes[conditional.round(13).argmax(-1)]
    common = classes[base.round(13).argmax(-1)]
    blind = roster.predict(STATES)
    packed = []
    for i, original in enumerate(histories):
        per_g = []
        for g in PERMS:
            h = original[:, g]
            weights = routing(mass, h)
            u, p = select(weights)
            z = LOOKUP[p]
            hist = np.bincount(codes(h), minlength=64)
            a = mass[:, LOOKUP] + .25
            conditional_mass = (a + hist) / (mass.sum(-1)[:, None, None] + 16 + len(h))
            joint = np.einsum("up,upz,upzy->zy", weights, conditional_mass,
                              conditional[:, LOOKUP])
            model = vote.decision_table(h)
            pred = [model, classes[hard.table[LOOKUP[hard.perms[u], z]]],
                    common[z], personal[u, z], classes[joint.round(13).argmax(-1)],
                    roster.predict(STATES, history=h),
                    forest.predict(np.column_stack((STATES, np.broadcast_to(hist/len(h), (64, 64))))),
                    blind]
            # Diagnostics with extra information are never eligible winners.
            canon = codes(STATES[:, np.argsort(g)])
            labels = vote.table_[LOOKUP[vote.routes_[i]][:, canon]]
            a0, a1, a2 = np.sort(labels, axis=0)
            pred.extend([classes[np.where(a1 == a2, a1, a0)], personal[i, canon]])
            per_g.append(np.stack(pred))
        packed.append(np.stack(per_g))
    return dict(pred=np.stack(packed), routes=vote.routes_, table=vote.classes_[vote.table_],
                fit=np.array([float(vote.training_accuracy_), float(vote.hard_training_accuracy_)]))
