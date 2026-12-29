"""Exact finite-law ceiling for a history-selected permutation and one shared table."""
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from math import lcm

import numpy as np

from gdm_estimators.roster import INVERSE, PERMS, STATES


@dataclass(frozen=True)
class Solution:
    """The witness predicts table[LOOKUP[perms[u], z]] on canonical packet code z."""

    value: Fraction
    perms: tuple[int, ...]
    table: np.ndarray
    total: int


def _weighted(counts):
    """Integer masses with equal total weight per person, including large uint64 inputs."""
    a = np.asarray(counts)
    if (a.ndim != 3 or not 2 <= a.shape[0] <= 6 or
            a.shape[1] != len(STATES) or a.shape[2] == 0):
        raise ValueError("Expected counts shaped (2..6, 64, classes) with at least one class")
    if a.dtype.kind not in "iu" or np.any(a < 0):
        raise ValueError("Expected nonnegative integer counts")

    # Convert before summation. Even the total for one person can overflow uint64.
    mass = a.astype(object)
    sizes = tuple(int(n) for n in mass.sum(axis=(1, 2)))
    if min(sizes) == 0:
        raise ValueError("Every person must have at least one query")
    common = lcm(*sizes)
    denom = common * len(sizes)
    for i, size in enumerate(sizes):
        mass[i] *= common // size
    # Every partial sum and candidate score is bounded by denom. Keep Python
    # integers for the full optimization if that bound does not fit in int64.
    if denom <= np.iinfo(np.int64).max:
        mass = mass.astype(np.int64)
    return mass, denom


def solve(counts: np.ndarray) -> Solution:
    """Maximize accuracy after revealing (person, slot assignment) to the selector.

    counts[u, z, y] counts queries in canonical order, with z = 16*a + 4*b + c.
    People have equal mass, and queries within a person are equiprobable.
    The selector can use the history but cannot see the query. The same
    64-entry classifier is used for every person and assignment.

    For a fixed table h, each person can pick one best canonical reorientation
    j, regardless of the incoming assignment g. On a received row z[g] use
    p = argsort(g)[PERMS[j]], so z[g][p] equals z[PERMS[j]]. Hence the value
    bounds all history-only selectors and is attainable if the histories
    distinguish every (person, g). Colliding histories may make it unattainable.

    Simultaneously reordering all inputs and relabelling h's entries leaves the
    objective unchanged, so the first person's orientation can be the identity.
    Ties select the lexicographically first orientation tuple, then the lowest
    maximizing class per entry (zero at an unseen code).
    """
    mass, denom = _weighted(counts)
    # Pushing z to LOOKUP[j,z] means reading the source row at INVERSE[j,x]
    # when computing the new mass at x. These directions differ for 3-cycles.
    aligned = mass[:, INVERSE, :]
    best, total = -1, 0
    for middle in product(range(len(PERMS)), repeat=len(mass)-2):
        pooled = aligned[0, 0].copy()
        for u, j in enumerate(middle, start=1):
            pooled += aligned[u, j]
        candidates = aligned[-1] + pooled  # all six choices for the last person
        scores = candidates.max(axis=2).sum(axis=1)
        total += len(scores)
        last = int(scores.argmax())
        score = int(scores[last])
        if score > best:
            best = score
            perms = (0, *middle, last)
            table = candidates[last].argmax(axis=1)
    return Solution(Fraction(best, denom), perms, table, total)


def frontier(counts: np.ndarray) -> tuple[Fraction, ...]:
    """Return exact selector ceilings for K = 1, ..., M shared tables.

    The selector can choose both a table and a permutation before seeing the
    query. Given (person, incoming assignment), any canonical orientation is
    available. For fixed tables a person's best table and canonical orientation
    can therefore be chosen independently of the incoming assignment. This
    partitions the people by table. Unused tables can duplicate an existing
    one and split a group, so exactly K nonempty groups suffice for K <= M.

    As in solve(), the bound is attainable when all history keys distinguish
    (person, assignment). Entry K-1 is the best accuracy, with equal person
    weights, not the accuracy of a rule fitted on separate training data.
    """
    a = np.asarray(counts)
    mass, denom = _weighted(a)
    people = len(a)
    # Store every subset's contribution to the whole population once. A
    # singleton needs only a pointwise maximum, regardless of its orientation.
    cost = {}
    best = {}
    for mask in range(1, 1 << people):
        indices = [i for i in range(people) if mask & (1 << i)]
        size = len(indices)
        if size == 1:
            hits = int(mass[indices[0]].max(axis=1).sum())
            cost[mask] = Fraction(hits, denom)
        else:
            cost[mask] = Fraction(size, people) * solve(a[indices]).value

        # Anchor the first group at the lowest set bit. Each unordered
        # partition then occurs once, and both proper subsets are cached.
        values = [cost[mask]] + [Fraction(0)] * (size-1)
        free = mask & (mask-1)
        remainder = free
        while remainder:
            first = cost[mask ^ remainder]
            for j, rest in enumerate(best[remainder], start=1):
                values[j] = max(values[j], first + rest)
            remainder = (remainder-1) & free
        best[mask] = tuple(values)
    return best[(1 << people)-1]
