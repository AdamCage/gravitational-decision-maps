import unittest
from decimal import Decimal
from unittest.mock import patch

import numpy as np

from crossing.affine_certificate import VoronoiCertificate
from crossing.affine_safe import BLOCK, METHODS, VerifiedVoronoi
from tools.flat_boundary_interval import FIXTURES, Flow, STEP, point


class SafeSigns(unittest.TestCase):
    def test_reflection_and_winner_tie_at_both_historical_failures(self):
        x = [[-.1], [0.], [.1]]
        for beta, time in ((.001, .15), (1., 1e-15)):
            for name in ("facet", "facet_then_interval"):
                with self.subTest(beta=beta, time=time, method=name):
                    solver = VerifiedVoronoi([[-1.], [1.]], beta, name)
                    result = solver.classify(x, time)
                    np.testing.assert_array_equal(result.initial, [0, -1, 1])
                    np.testing.assert_array_equal(result.stable, [True, False, True])
                    self.assertFalse(result.switched.any())
                    self.assertFalse(result.facet_failures.any())

    def test_zero_jensen_lower_bound_on_a_non_slab_query(self):
        # A third site to the right pulls a left-side query toward the tie.
        # With a close third site one rival plane is unresolved. The
        # switch witness must handle a vanishing lower bound on psi.
        solver = VerifiedVoronoi([[-1.], [1.], [1.2]], .001, "facet")
        ans = solver.classify([[-1e-4]], .15)
        self.assertFalse(ans.facet_failures.any())
        self.assertEqual(ans.initial[0], 0)
        self.assertTrue(ans.unresolved[0])
        farther = VerifiedVoronoi([[-1.], [1.], [1.5]], .001, "facet")
        self.assertTrue(farther.classify([[-1e-4]], .15).stable[0])

    def test_one_sided_switch_and_hybrid(self):
        sites = [[-1.], [1.], [1.2]]
        for name in METHODS:
            answer = VerifiedVoronoi(sites, 1., name).classify([[1e-6], [-1e-6]], .15)
            np.testing.assert_array_equal(answer.stable, [True, False])
            np.testing.assert_array_equal(answer.switched, [False, True])

    def test_block_extrema_match_unblocked_intervals(self):
        rng = np.random.default_rng(541)
        centers = rng.normal(size=(BLOCK + 3, 5))
        old = VoronoiCertificate(centers, 3.)
        solver = VerifiedVoronoi(centers, 3., "facet")
        current = solver.solvers["facet"]
        for exact, blocked in ((old.projected_lo, current.low), (old.projected_hi, current.high)):
            np.testing.assert_array_equal(blocked.lo, exact.lo)
            np.testing.assert_array_equal(blocked.hi, exact.hi)
        x = rng.normal(size=(100, 5))
        for t in (.15, .5, 1.25):
            archived = old.classify(x, t)
            result = solver.classify(x, t)
            np.testing.assert_array_equal(result.initial, archived.initial)
            np.testing.assert_array_equal(result.stable, archived.slab_stable | archived.stable)
            np.testing.assert_array_equal(result.switched, archived.switched)

    def test_matched_decimal_tubes_and_endpoint_on_binary64_fixture(self):
        case = FIXTURES["centered_cospherical"]
        sites, rows = (np.array(case[key], dtype=float) for key in ("sites", "queries"))
        beta, t = float(case["beta"]), .125
        exact = lambda x: Decimal.from_float(float(x))
        flow = Flow(dict(sites=[list(map(exact, row)) for row in sites], beta=exact(beta)))
        verdict = VerifiedVoronoi(sites, beta).classify(rows, t)
        self.assertTrue(verdict.switched.any())
        self.assertTrue(verdict.stable.any())
        for i, row in enumerate(rows):
            box = tuple(point(exact(v)) for v in row)
            self.assertEqual(flow.winner(box), verdict.initial[i])
            for _ in range(int(exact(t)/STEP)):
                tube, box = flow.step(box)
                if verdict.stable[i]:
                    self.assertIn(flow.winner(tube), (None, verdict.initial[i]))
            if verdict.switched[i]:
                self.assertIsNotNone(flow.winner(box))
                self.assertNotEqual(flow.winner(box), verdict.initial[i])

    def test_overflow_isolated_to_single_row(self):
        solver = VerifiedVoronoi([[-2.], [2.]], 1.)
        mixed = solver.classify([[.1], [np.finfo(float).max], [0.], [-.1]], .15)
        np.testing.assert_array_equal(mixed.unresolved, [False, True, True, False])
        np.testing.assert_array_equal(mixed.initial, [1, -1, -1, 0])
        for flags in (mixed.facet_failures, mixed.interval_failures):
            np.testing.assert_array_equal(flags, [False, True, False, False])

    def test_failed_preparation_falls_back_to_score_interval(self):
        # Cancellation in a squared site distance prevents a positive lower bound.
        sites = [[1.], [1. + 1e-15], [3.]]
        queries = [[3.], [1.], [0.]]
        answer = VerifiedVoronoi(sites, 1.).classify(queries, .15)
        interval = VerifiedVoronoi(sites, 1., "interval").classify(queries, .15)
        self.assertTrue(answer.facet_failures.all())
        self.assertFalse(answer.interval_failures.any())
        self.assertTrue(answer.stable[0])
        np.testing.assert_array_equal(answer.initial, interval.initial)
        np.testing.assert_array_equal(answer.stable, interval.stable)
        np.testing.assert_array_equal(answer.switched, interval.switched)
        self.assertEqual(answer.row_steps, interval.row_steps)

    def test_subnormal_time_cannot_be_subdivided(self):
        tiny = np.nextafter(0., 1.)
        answer = VerifiedVoronoi([[-1.], [1.]], 1.).classify([[.1], [0.]], tiny)
        np.testing.assert_array_equal(answer.stable, [True, False])
        np.testing.assert_array_equal(answer.interval_failures, [False, True])
        self.assertTrue(answer.unresolved[1])

    def test_logical_contradictions_are_fatal(self):
        solver = VerifiedVoronoi([[-1.], [1.]], .8, "interval")
        with patch.object(solver.solvers["interval"], "classify",
                          side_effect=ArithmeticError("Disjoint validated enclosures")):
            with self.assertRaisesRegex(ArithmeticError, "Disjoint"):
                solver.classify([[1.]], .2)

    def test_invalid_queries_and_empty_input(self):
        solver = VerifiedVoronoi([[-1.], [1.]], 1.)
        self.assertFalse(len(solver.classify(np.empty((0, 1)), .25).stable))
        for x, t in (([[np.inf]], 1.), ([[1., 2.]], 1.), ([[.1]], 0.), ([[.1]], np.nan)):
            with self.assertRaises(ValueError):
                solver.classify(x, t)
        with self.assertRaises(ValueError):
            VerifiedVoronoi([[-1.], [1.]], 1., "unknown")


if __name__ == "__main__":
    unittest.main()
