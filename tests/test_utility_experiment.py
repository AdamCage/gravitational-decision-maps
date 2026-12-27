import unittest

import numpy as np

from gdm_estimators import encode_scores
from gdm_estimators.utility import CostAwareRecovery
from utility_study import design as d, experiment as ex, gates, routing, scoring, training


class FullExperiment(unittest.TestCase):
    def test_strict_gates(self):
        names = ("context","full","raw","b0","global3","v2_1","v2_8","mae_1","mae_8")
        rows = {k:dict(utility_pp=.5,ci95_pp=[.1,.8],paired2_ci95_pp=[.2,.9]) for k in names}
        clean = dict(contrasts=dict(raw=dict(losses=4,wins=1)),frames=1000)
        self.assertTrue(all(gates.checks(dict(contrasts=rows),clean)["passed"].values()))
        rows["b0"]["ci95_pp"][0]=0
        rows["v2_1"]["utility_pp"]=.2499
        clean["contrasts"]["raw"]["wins"]=0
        self.assertFalse(any(gates.checks(dict(contrasts=rows),clean)["passed"].values()))

    def test_one_synthetic_replay(self):
        rng = np.random.default_rng(42)
        z = encode_scores(rng.normal(size=(2304,9)))
        block = dict(cal=z[:1280],query=z[1280:],ids=np.arange(1024))
        with self.assertRaises(ValueError):
            ex.build(("food_sim",0,dict(block,labels=np.arange(1024))))
        x,cal,p = ex.build(("food_sim",0,block))
        channel = training.fit_channel(x,cal,0)
        rows = [training._windows(channel,p[k],block["ids"],np.arange(1024)%9)
                for k in ("stable","partial","clean","single")]
        args = [np.concatenate([row[k] for row in rows]) for k in ("free","paid","pred","labels")]
        policy = CostAwareRecovery().fit(*args,np.repeat((0,1),32))
        a,sha = ex.evaluate(policy,channel,p["main"],block["ids"])
        self.assertEqual(len(sha),64)
        self.assertEqual(set(routing.NAMES),set(scoring.NAMES))
        for k,r in routing.routes(a).items():
            np.testing.assert_array_equal(a[k],r)
        check = a["pred"][np.arange(d.W),a["mode/active3"]]
        np.testing.assert_array_equal(a["live"],check)
