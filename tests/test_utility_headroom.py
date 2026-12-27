import unittest

import numpy as np

from utility_study.headroom import bounds, detail


class Hindsight(unittest.TestCase):
    def test_equal_net_prefers_cheaper(self):
        # The second window ties budgets 1 and 2 at unit price.
        c = np.array([[[60,59,48,60,55],[20,23,24,24,27]]],dtype="u1")
        out = bounds(c,64)
        self.assertEqual(out[0]["net"],7)
        self.assertEqual(out[0]["probes"],8)
        self.assertEqual(out[3]["net"],2)
        self.assertEqual(out[3]["probes"],1)
        self.assertEqual(out[3]["upper_pp"],200/128)
        self.assertEqual(out[3]["windows"],1)
        self.assertEqual(out[4]["net"],1)

    def test_budget_is_a_constraint(self):
        # A third action is perfect but none of the fitted rules would choose it.
        y = np.zeros((1,1,5),dtype="u1")
        a = dict(pred=np.ones((1,1,3,5),dtype="u1"),states=np.zeros((1,1),dtype="u1"))
        a["pred"][:,:,2] = 0
        for key in ["full","b0","b1","b2","b4","b8"]+[f"active{i}" for i in range(5)]:
            a["mode/"+key] = np.zeros((1,1),dtype="u1")
            a["cost/"+key] = np.zeros((1,1),dtype="u1")
        result = detail(a,y)
        self.assertEqual(result["free_action_ceiling"],5)
        self.assertTrue(all(x["upper_pp"]==0 for x in result["budgets"]))
        a["mode/active1"][:] = 2
        with self.assertRaises(ValueError):
            detail(a,y)

    def test_invalid_hits(self):
        for c in (np.zeros((1,1,5)),np.zeros((1,1,4),int),np.full((1,1,5),65)):
            with self.assertRaises(ValueError):
                bounds(c,64)
