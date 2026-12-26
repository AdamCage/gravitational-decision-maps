"""Outward-rounded, division-free sign tests and row-local fallback.

The immutable historical kernels supply arithmetic on binary64 intervals.
Encoded finite inputs denote exact reals. Gradual underflow is required.
A stable verdict covers the whole path, a switch means strict terminal loss
of the initial winner. No label is inferred on ties or unresolved rows.
"""
from typing import NamedTuple

import numpy as np

from crossing.affine_certificate import (
    Bounds, HALF, ONE, dot_rows, exponential_weights, negative_exp, sum_last,
)
from crossing.affine_score_interval import ScoreInterval


METHODS = ("facet", "interval", "facet_then_interval")
LADDER = (1, 4, 16, 64)
BLOCK = 8


class Decision(NamedTuple):
    initial: np.ndarray
    stable: np.ndarray
    switched: np.ndarray
    row_steps: int
    facet_failures: np.ndarray
    interval_failures: np.ndarray

    @property
    def unresolved(self):
        return ~(self.stable | self.switched)


def _blank(n):
    return Decision(np.full(n, -1, dtype=int), np.zeros(n, bool), np.zeros(n, bool), 0,
                    np.zeros(n, bool), np.zeros(n, bool))


def _merge(first, second, indices):
    """Overlay results for previously undecided rows, retaining failure flags."""
    known = first.initial[indices]
    if np.any((known >= 0) & (second.initial >= 0) & (known != second.initial)):
        raise RuntimeError("Two certified starting labels disagree")
    first.initial[indices] = np.maximum(known, second.initial)
    first.stable[indices] = second.stable
    first.switched[indices] = second.switched
    first.facet_failures[indices] |= second.facet_failures
    first.interval_failures[indices] |= second.interval_failures
    return first._replace(row_steps=first.row_steps + second.row_steps)


def _projected_extrema(site_scores, offsets, pair_average, distance, tied, beta):
    """Reduce projection ranges in blocks of leaders, without a K^4 array."""
    k = len(tied)
    shape = (k, k, k)
    minima = Bounds(np.empty(shape), np.empty(shape))
    maxima = Bounds(np.empty(shape), np.empty(shape))
    for start in range(0, k, BLOCK):
        s = slice(start, start + BLOCK)
        o = offsets.select(s)
        scaled = o / distance.select((s, slice(None), None))
        projected = (site_scores - pair_average.select((s, ..., None))
                     - o.select((..., None)) * scaled.select((..., None, slice(None)))) / beta
        for values, low, high in zip(projected, minima, maxima, strict=True):
            low[s] = np.where(tied[s], 0, values.min(-2))
            high[s] = np.where(tied[s], 0, values.max(-2))
    return minima, maxima


class _Facet:
    """Equal-mass Voronoi prepass. All rival planes are retained."""

    def __init__(self, sites, beta):
        self.sites, self.beta = sites, Bounds.exact(beta)
        gram = dot_rows(sites, sites)
        k = len(sites)
        index = np.arange(k)
        norm2 = gram.select((index, index))
        self.bias = norm2 * HALF
        scores = gram - self.bias
        leader = scores.T.select((slice(None), None))
        rival = scores.T.select((None, slice(None)))
        self.offsets = leader - rival
        pair_average = (leader + rival) * HALF
        d = norm2.select((slice(None), None)) + norm2 - gram * Bounds.exact(2)
        diagonal = np.eye(k, dtype=bool)
        self.distance = Bounds(np.where(diagonal, 1, d.lo), np.where(diagonal, 1, d.hi))
        i, j, l = np.ogrid[:k, :k, :k]
        self.tied = (l == i) | (l == j)
        self.low, self.high = _projected_extrema(
            scores, self.offsets, pair_average, self.distance, self.tied, self.beta)
        span = Bounds.exact(self.offsets.hi.max(-1)) - Bounds.exact(self.offsets.lo.min(-1))
        rate = span * span / (self.distance * self.beta * Bounds.exact(4)) - ONE
        self.rate = Bounds.exact(np.maximum(rate.hi, 0))
        self.drift = Bounds(np.where(self.tied, 0, self.offsets.lo),
                            np.where(self.tied, 0, self.offsets.hi))

    def classify(self, queries, horizon):
        time = Bounds.exact(horizon)
        decay = negative_exp(-time)
        # 0 < 1-exp(-T) <= min(1,T). Neither it nor the Jensen factor
        # need a strictly positive *computed* lower endpoint.
        motion = ONE - decay
        move = Bounds(np.maximum(0, motion.lo), np.minimum(min(1., horizon), motion.hi))
        scores = dot_rows(queries, self.sites) - self.bias
        winner = scores.lo.argmax(axis=-1)
        others = winner[:, None] != np.arange(len(self.sites))
        leader = scores.select((np.arange(len(queries)), winner, None))
        margin = leader - scores
        verified = np.all((margin.lo > 0) | ~others, axis=-1)
        result = _blank(len(winner))
        result.initial[verified] = winner[verified]

        # The global slab uses only the worst negative normal offset.
        discounted = margin * decay
        loss = np.maximum(0, -self.drift.lo[winner].min(axis=-1))
        slab = discounted - move * Bounds.exact(loss)
        result.stable[:] = verified & np.all((slab.lo > 0) | ~others, axis=-1)
        ids = np.flatnonzero(verified & ~result.stable)
        if not len(ids):
            return result

        key = winner[ids]
        rivals = others[ids]
        margins = margin.select(ids)
        offsets = self.offsets.select(key)
        pair_average = (leader.select(ids) + scores.select(ids)) * HALF
        projection = (scores.select((ids, None)) - pair_average.select((..., None))
                      - (margins / self.distance.select(key)).select((..., None)) * offsets) / self.beta
        tied = self.tied[key]
        projection = Bounds(np.where(tied, 0, projection.lo), np.where(tied, 0, projection.hi))
        step = move * Bounds(np.minimum((self.low.select(key) - projection).lo, 0),
                             np.maximum((self.high.select(key) - projection).hi, 0))
        weights = exponential_weights(projection + step)
        drift = self.drift.select(key)
        # Multiply the positive-margin test by 1-exp(-T) before enclosing it.
        stable_sign = sum_last((discounted.select((ids, ..., None)) + move * drift) * weights)
        stable = np.all((stable_sign.lo > 0) | ~rivals, axis=-1)
        result.stable[ids] = stable

        # Only unresolved rows require a switch witness. Jensen supplies
        # psi=T*exp(-U*T/2)>0. Evaluate sum w_i (margin + psi*drift_i)
        # directly. If psi.lo rounds to zero, no reciprocal is taken.
        left = np.flatnonzero(~stable)
        if len(left):
            rate_time = self.rate.select(key[left]) * time * HALF
            psi = time * negative_exp(Bounds(-rate_time.hi, np.minimum(-rate_time.lo, 0)))
            signed = margins.select((left, ..., None)) + psi.select((..., None)) * drift.select(left)
            flip = sum_last(signed * weights.select(left))
            result.switched[ids[left]] = np.any((flip.hi < 0) & rivals[left], axis=-1)
        return result


def _attempt(method, solver, queries, horizon):
    """Bisect arithmetic failures. Contradictions and invalid inputs are fatal."""
    if len(queries) and solver is not None:
        try:
            if method == "facet":
                return solver.classify(queries, horizon)
            answer = solver.classify(queries, horizon, LADDER)
            return Decision(*answer, np.zeros(len(queries), bool), np.zeros(len(queries), bool))
        except ArithmeticError as exc:
            if not isinstance(exc, FloatingPointError) and str(exc) not in {
                "The denominator must have a positive lower bound",
                "Expected finite nonpositive exponential arguments",
                "The encoded horizon does not admit this exact dyadic subdivision",
            }:
                raise
        if len(queries) > 1:
            mid = len(queries) // 2
            result = _blank(len(queries))
            for block in (slice(0, mid), slice(mid, None)):
                part = _attempt(method, solver, queries[block], horizon)
                result = _merge(result, part, block)
            return result
    result = _blank(len(queries))
    failure = result.facet_failures if method == "facet" else result.interval_failures
    failure[:] = True
    return result


class VerifiedVoronoi:
    """Prepared facet, score-interval or eager hybrid solver.

    Arithmetic failures are reported per row and per stage. If preparation
    cannot validate a denominator, that stage abstains on every attempted
    row. A hybrid retries all undecided rows using the other stage.
    """

    @np.errstate(over="raise", invalid="raise", divide="raise", under="ignore")
    def __init__(self, sites, beta, method="facet_then_interval"):
        sites = np.array(sites, dtype=np.float64, copy=True)
        beta = float(beta)
        if (sites.ndim != 2 or len(sites) < 2 or sites.shape[1] < 1 or not np.isfinite(sites).all()
                or not np.isfinite(beta) or beta <= 0 or method not in METHODS):
            raise ValueError("Provide finite sites, a positive bandwidth and a known method")
        self.dim = sites.shape[1]
        self.method = method
        self.solvers = {}
        for name, cls in (("facet", _Facet), ("interval", ScoreInterval)):
            if method in (name, "facet_then_interval"):
                try:
                    self.solvers[name] = cls(sites, beta)
                except ArithmeticError as exc:
                    if not isinstance(exc, FloatingPointError) and str(exc) != (
                            "The denominator must have a positive lower bound"):
                        raise
                    self.solvers[name] = None

    @np.errstate(over="raise", invalid="raise", divide="raise", under="ignore")
    def classify(self, queries, horizon):
        queries = np.asarray(queries, dtype=np.float64)
        horizon = float(horizon)
        if (queries.ndim != 2 or queries.shape[1] != self.dim or not np.isfinite(queries).all()
                or not np.isfinite(horizon) or horizon <= 0):
            raise ValueError("Provide finite compatible rows and a positive horizon")
        if self.method == "interval":
            return _attempt("interval", self.solvers["interval"], queries, horizon)
        result = _attempt("facet", self.solvers["facet"], queries, horizon)
        if self.method == "facet_then_interval":
            remaining = np.flatnonzero(result.unresolved)
            if len(remaining):
                part = _attempt("interval", self.solvers["interval"], queries[remaining], horizon)
                result = _merge(result, part, remaining)
        return result
