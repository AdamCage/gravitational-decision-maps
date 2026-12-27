import unittest

import numpy as np

from drift_study import scoring, experiment as ex


class ScoreTests(unittest.TestCase):
    def test_integer_thresholds_and_positive_intervals(self):
        c = dict(wins=26, losses=0, ci95_pp=[.01,2.], paired2_ci95_pp=[.02,1.])
        self.assertTrue(scoring._gate(c, 5120, 1))
        self.assertFalse(scoring._gate(c, 5120, 2))
        c["paired2_ci95_pp"][0] = 0.
        self.assertFalse(scoring._gate(c, 5120, 1))

    def test_perfect_detection_can_fail_both_accuracy_tests(self):
        states = np.array([[0,1,0,2,0,3,0,4]*2])
        y = np.zeros((1,16,64), dtype=int)
        data = dict(ids=y, clean=y, clean_switch=y, states=states)
        for k in ex.METHODS:
            data["pred/"+k] = y
            data["error/"+k] = np.zeros((1,16,2))
        for k in ex.POLICIES:
            data["mode/"+k] = (states > 0).astype(int)
        for k in ex.DETECTORS:
            data["diag/"+k] = np.zeros((1,16,5))
            data["diag/"+k][:,:,1] = states == 0
        info = dict(panel="main", source="mock", parameter_bytes=11, d=3)
        r = scoring.score(data, [info], y)
        self.assertEqual(r["passed"], dict(detection=True, fixed=False, selectors=False))
        self.assertEqual(r["correct_per_transmission"]["switch"], 64/72)
        self.assertEqual(r["correct_per_transmission"]["full"], 1.)
        self.assertEqual(r["correct_per_transmission"]["probe1"], 64/65)
        with self.assertRaises(ValueError):
            scoring.score(data, [info], y.ravel())
