import unittest

import numpy as np

from drift_study.retest_breakdown import ceiling
from drift_study.retest_latency import summary


class CeilingTest(unittest.TestCase):
    def test_cost_is_computed_from_paired_durations(self):
        samples = dict(full=[[0,1500000]]*48,mae=[[100000,100000]]*48,
                       v2=[[100000,700000],[200000,100000],[400000,200000]]*16)
        self.assertAlmostEqual(summary(samples)["v2"]["total_ms"],.6)
        self.assertAlmostEqual(summary(samples)["v2"]["selection_ms"],.2)
        samples["mae"].pop()
        with self.assertRaises(ValueError):
            summary(samples)

    def test_one_action_per_window(self):
        fixed = np.array([[[4,2,1],[0,2,3]]])
        report = ceiling(fixed,np.array([[2,3]]),4)
        self.assertEqual(report["correct_fixed"],4)
        self.assertEqual(report["correct_ideal"],7)
        self.assertEqual(report["optimal_windows"],1)
        self.assertEqual(report["break_even_probes"],3.)
        self.assertAlmostEqual(report["ideal_per_100"],100*7/24)
        self.assertEqual(report["fixed_per_100"],50.)

    def test_cannot_use_an_unavailable_decision(self):
        with self.assertRaises(ValueError):
            ceiling(np.array([[[4,2,1]]]),np.array([[3]]),4)
        with self.assertRaises(ValueError):
            ceiling(np.array([[[0,0,0]]]),np.array([[0]]),4)
