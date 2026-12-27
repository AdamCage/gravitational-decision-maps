import unittest

import numpy as np

from drift_study import retest, retest_score as scorer


class RetestScore(unittest.TestCase):
    def test_stricter_specificity(self):
        results = {}
        for tag,(_,p) in retest.roster().items():
            results[tag] = dict(passed=dict(detection=True,fixed=False,selectors=False),
                                specificity_passed=tag != "food_rate")
        r = scorer.combined(results)
        self.assertTrue(r["simulation"]["passed"]["detection"])
        self.assertFalse(r["simulation"]["passed"]["structural"])
        self.assertNotIn("specificity", r["measurement"]["passed"])

    def test_alarm_and_policy_are_distinct(self):
        state = np.array([[0,1,0,2,0,3,0,4]*2])
        y = np.arange(640).reshape(1,16,40) % 4
        data = dict(ids=y, clean=y, clean_v2=y, states=state)
        for k in (*retest.ex.METHODS,*retest.BUDGET):
            data["pred/"+k] = y
            data["error/"+k] = np.zeros((1,16,2))
        for k in (*retest.ex.POLICIES,*retest.BUDGET):
            data["mode/"+k] = np.zeros_like(state)
        for k in retest.ex.DETECTORS:
            data["diag/"+k] = np.zeros((1,16,5))
        for k in retest.BUDGET:
            data["struct/"+k] = np.zeros((1,16,4))
            data["struct/"+k][:,:,3] = state > 0
        runs = [dict(panel="main",d=4,source="mock",parameter_bytes=10,coupled=3)]
        r = scorer.score(data,runs,y)
        self.assertEqual(r["passed"],dict(detection=True,fixed=False,selectors=False))
        self.assertEqual(r["policies"]["v2"]["modes"]["full"],16)
        self.assertEqual(r["correct_per_transmission"]["v2_1"],40/41)
