"""OrbitVote: fit one class table with three permutation votes per profile."""
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations_with_replacement

import numpy as np

from gdm_estimators.roster import LOOKUP, PERMS, STATES
from .ceiling import Solution, _weighted, solve


# Sorted triples enumerate all 56 multisets in lexicographic order.
ROUTES = np.array(list(combinations_with_replacement(range(len(PERMS)), 3)), dtype=np.intp)
ROUTES.flags.writeable = False


def _decisions(table, routes):
    """Output [route, canonical code] integer decisions for a three-vote rule."""
    low, middle, high = np.sort(table[LOOKUP[routes]], axis=1).transpose(1, 0, 2)
    # Either the two larger votes agree, or the smallest label wins (including
    # a three-way tie). A median alone would break a three-way tie incorrectly.
    return np.where(middle == high, middle, low)


@dataclass(frozen=True)
class Vote:
    """A shared table, canonical routes, exact training accuracy and hard baseline."""

    table: np.ndarray
    routes: np.ndarray
    value: Fraction
    hard: Solution

    def decisions(self) -> np.ndarray:
        """Return [M, 64] labels on canonical packets, one row per fitted profile.

        For profile u and canonical code z, each r in routes[u] casts the vote
        table[LOOKUP[r, z]]. The least class index wins ties. No assignment or
        profile inference for an unseen history is performed by this method.
        """
        return _decisions(self.table, self.routes)


def _tables(mass, first):
    yield first
    pooled = mass.sum(axis=0).argmax(axis=1)
    yield pooled
    for person in mass:
        yield np.where(person.sum(axis=1) > 0, person.argmax(axis=1), pooled)


def fit_vote(counts: np.ndarray) -> Vote:
    """Fit OrbitVote to integer canonical counts [M, 64, classes], 2 <= M <= 6.

    Search the optimal hard alignment table, the equal-person pooled MAP
    table, then each person's MAP table with unseen rows filled from the pool.
    For each candidate, maximize hits independently per person over triples
    of routes. Equal scores retain the first table and the lexicographically
    first route triple per person. Every person contributes equal total mass.

    Repeating the optimal hard permutation three times is feasible for every
    profile on the first table. Thus value >= hard.value on the input counts.
    The search is exact over these candidate tables only.
    """
    hard = solve(counts)
    mass, denom = _weighted(counts)
    people = np.arange(len(mass))
    codes = np.arange(len(STATES))
    best = -1
    for table in _tables(mass, hard.table):
        pred = _decisions(table, ROUTES)
        scores = mass[:, codes, pred].sum(axis=2)
        route_ids = scores.argmax(axis=1)
        hits = int(scores[people, route_ids].sum())
        if hits > best:
            best = hits
            winner = table.copy()
            routes = ROUTES[route_ids]
    return Vote(winner, routes, Fraction(best, denom), hard)
