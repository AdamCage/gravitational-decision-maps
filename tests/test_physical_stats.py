"""Synthetic, CPU-only checks of the time-block audit."""
import json
import unittest

import numpy as np

from physical_study.stats import diagnostics, summarize


class PhysicalContrasts(unittest.TestCase):
    def setUp(self):
        self.y = np.zeros(8, dtype=np.int16)
        self.rep = np.repeat([7, 3], 4)
        self.block = np.tile([5, 6, 7, 8], 2)
        self.pred = dict(profile=np.array([0, 1, 1, 0, 0, 0, 1, 1]),
                         selected=np.array([1, 0, 2, 1, 1, 0, 0, 1]),
                         raw=self.y.copy(), clean=np.full(8, 2))

    def test_signed_contrasts_and_changed_errors(self):
        report = summarize(self.pred, self.y, self.block, self.rep)
        self.assertEqual(report["design"]["replicate_ids"], [7, 3])
        self.assertEqual(report["design"]["resamples"], 10_000)
        self.assertEqual(report["accuracy"], dict(profile=.5, selected=.375, raw=1., clean=0.))
        c = report["contrasts"]
        self.assertNotIn("profile", c)
        a = c["selected"]
        self.assertEqual(a["by_replicate_pp"], [25., 0.])
        self.assertEqual(a["delta_pp"], 12.5)
        self.assertEqual((a["wins"], a["losses"], a["wrong_to_wrong"], a["changed"]),
                         (3, 2, 1, 6))
        self.assertEqual(c["raw"]["delta_pp"], -50.)
        self.assertEqual(c["clean"]["delta_pp"], 50.)
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)

    def test_direct_bootstrap_reference_with_shared_draws(self):
        # Nonconstant within-block accuracy forces resampling of whole clusters.
        rng = np.random.default_rng(3532)
        n = 2 * 12 * 5
        y = rng.integers(0, 3, n)
        pred = {k: rng.integers(0, 3, n) for k in (*self.pred, "extra")}
        rep = np.repeat([4, 2], n // 2)
        block = np.repeat(np.arange(24), 5)
        seed = 19301
        report = summarize(pred, y, block, rep, seed)
        reverse = dict(reversed(list(pred.items())))
        self.assertEqual(report, summarize(reverse, y, block, rep, seed))
        for width, field in [(1, "ci95_pp"), (2, "paired2_ci95_pp")]:
            k = 12 // width
            draw = np.random.default_rng(seed + width - 1).integers(k, size=(2, 10_000, k))
            groups = np.arange(n).reshape(2, k, width * 5)
            ids = groups[np.arange(2)[:, None, None], draw]
            for name, result in report["contrasts"].items():
                profile_ok = (pred["profile"] == y)[ids]
                other_ok = (pred[name] == y)[ids]
                net = profile_ok.sum((0, 2, 3)) - other_ok.sum((0, 2, 3))
                expected = np.percentile(100 * net / n, [2.5, 97.5])
                np.testing.assert_array_equal(result[field], expected)

    def test_no_independent_resampling_of_related_frames(self):
        # Exact within-block copies add no independent observations.
        initial = summarize(self.pred, self.y, self.block, self.rep)
        repeated = summarize({k: np.repeat(v, 20) for k, v in self.pred.items()},
                             np.repeat(self.y, 20), np.repeat(self.block, 20), np.repeat(self.rep, 20))
        for name, c in initial["contrasts"].items():
            for key in ("ci95_pp", "paired2_ci95_pp", "delta_pp", "by_replicate_pp"):
                self.assertEqual(c[key], repeated["contrasts"][name][key])

    def test_strata_and_adjacent_pairs(self):
        # Every run is constant. Resampling across replicates would give a wide interval.
        p = dict(self.pred, profile=np.repeat([0, 1], 4), selected=np.repeat([1, 0], 4))
        c = summarize(p, self.y, self.block, self.rep)["contrasts"]["selected"]
        self.assertEqual(c["ci95_pp"], [0., 0.])
        self.assertEqual(c["by_replicate_pp"], [100., -100.])
        p = dict(self.pred, profile=np.tile([0, 1], 4), selected=np.tile([1, 0], 4))
        c = summarize(p, self.y, np.arange(8), np.zeros_like(self.y))["contrasts"]["selected"]
        self.assertEqual(c["paired2_ci95_pp"], [0., 0.])
        self.assertLess(c["ci95_pp"][0], 0.)
        self.assertGreater(c["ci95_pp"][1], 0.)

    def test_invalid_inputs(self):
        for pred in ({}, dict(self.pred, raw=self.y[:-1]), dict(self.pred, profile=self.y[:, None]),
                     dict(self.pred, selected=self.y.astype(float)), dict(self.pred, raw=self.y-1),
                     dict(self.pred, extra=self.y.astype(bool)), {**self.pred, "": self.y}):
            with self.subTest(pred=tuple(pred)), self.assertRaises(ValueError):
                summarize(pred, self.y, self.block, self.rep)
        for y, block, rep in [
                (self.y.astype(float), self.block, self.rep), (self.y, self.block[:-1], self.rep),
                (self.y, self.block, np.tile([0, 1], 4)), (self.y, self.block, [0]*2 + [1]*6),
                (self.y, [1, 2, 1, 2]*2, self.rep), (self.y, [0, 0, 2, 2]*2, self.rep),
                (self.y, [1, 1, 1, 2]*2, self.rep), (self.y, [1, 1, 2, 2, 1, 2, 3, 4], self.rep),
                (self.y, np.zeros(8, int), self.rep), (self.y, self.block, self.rep.astype(float)),
                (self.y[:0], [], [])]:
            with self.subTest(block=block, rep=rep), self.assertRaises(ValueError):
                summarize(self.pred, y, block, rep)
        for seed in (-2, 2.5, True):
            with self.assertRaises(ValueError):
                summarize(self.pred, self.y, self.block, self.rep, seed)


class PhysicalDiagnostics(unittest.TestCase):
    def test_direction_and_peak_concentration(self):
        z = np.zeros((4, 4))
        x = np.array([[0, 0, 0, 0], [0, 2, 0, 0], [-1, -1, -1, -1], [1, -1, 0, 0]])
        stats = diagnostics(z, x, z)
        self.assertEqual(json.loads(json.dumps(stats, allow_nan=False)), stats)
        r = stats["received"]
        self.assertEqual(r["peak_count_histogram"], [1, 1, 1, 0, 1])
        self.assertEqual((r["peak_rows"], r["peak_rate"], r["peaks_total"]), (3, .75, 7))
        self.assertEqual(r["sum_gate_rate"], .5)
        self.assertEqual(r["clean_agreement"], .75)
        self.assertEqual(r["mae"], .5)
        self.assertAlmostEqual(r["rmse"], np.sqrt(10/16))
        self.assertAlmostEqual(r["mean_abs_common_cosine"], .5)
        self.assertAlmostEqual(r["mean_peak_energy_fraction"], 1.75/3)
        fixed = stats["corrected"]
        self.assertEqual(fixed["zero_error_rows"], 4)
        self.assertEqual(fixed["mae"], 0.)
        self.assertEqual(fixed["rmse"], 0.)
        self.assertIsNone(fixed["mean_abs_common_cosine"])
        self.assertIsNone(fixed["mean_peak_energy_fraction"])

    def test_strict_gates_and_tiny_changes(self):
        z = np.zeros((3, 3))
        x = np.array([[.25, 0., 0.], [-.1, 0., 0.], [1e-250, 0., 0.]])
        r = diagnostics(z, x, z)["received"]
        self.assertEqual(r["sum_gate_rate"], 1/3)
        self.assertEqual(r["peak_rows"], 0)
        self.assertEqual(r["zero_error_rows"], 0)
        self.assertAlmostEqual(r["mean_abs_common_cosine"], 1/np.sqrt(3))
        self.assertEqual(r["mean_peak_energy_fraction"], 1.)
        # The gate uses the measured row sum, not the sum of residuals.
        self.assertEqual(diagnostics(x, x, x)["received"]["sum_gate_rate"], 1/3)

    def test_bad_matrices(self):
        z = np.zeros((3, 3))
        for bad in (z[:0], z[0], z[:, :2], z.astype(complex), z.astype(str), z+np.nan, z+np.inf):
            with self.assertRaises(ValueError):
                diagnostics(z, bad, z)
