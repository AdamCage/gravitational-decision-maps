import unittest
from types import SimpleNamespace
import numpy as np
from threadpoolctl import threadpool_limits

from utility_study import extension as e, extension_scoring as s


class Extension(unittest.TestCase):
    def test_schedule(self):
        rng = np.random.default_rng(42)
        z,q = rng.normal(size=(1280,49)),rng.normal(size=(1024,49))
        x,p = e.stream(z,q,0)
        self.assertEqual(p["probe_x"].shape,(16,8,49))
        self.assertEqual(p["query"].shape,(16,64,49))
        np.testing.assert_array_equal(np.bincount(p["states"]),[8,2,2,2,2])
        np.testing.assert_array_equal(x,e.stream(z,q,0)[0])
        self.assertFalse(np.array_equal(x,e.stream(z,q,5)[0]))
        with self.assertRaises(ValueError):
            e.stream(z,q,30)

    def test_callback(self):
        data = np.arange(16*8*49).reshape(16,8,49)
        panel = dict(query=np.zeros((16,64,49)),probe_x=data,probe_z=-data)
        def run(reqs,paid):
            def recover(channel,q,request,price):
                self.assertEqual(price,1/16)
                for b in reqs:
                    x,z = request(b)
                    self.assertEqual(x.shape,(b,49))
                    np.testing.assert_array_equal(x,-z)
                    x[:] = -1
                return q,SimpleNamespace(probes=paid)
            e._live(SimpleNamespace(recover=recover),None,panel)
        run([],0)
        run([2],2)
        self.assertTrue((data>=0).all())
        for requests,paid in (([1],0),([],1),([1,1],2),([3],3)):
            with self.assertRaises(ValueError):
                run(requests,paid)

    def test_scoring(self):
        sh = s.SHAPE
        y = np.zeros((*sh,64),dtype="u1")
        a = dict(pred=np.zeros((*sh,3,64),dtype="u1"),values=np.zeros((*sh,5)),
                 gains=np.zeros((*sh,5,3)),mean_gain=np.zeros((*sh,3)))
        a["pred"][:,:,0,0] = 1
        for k in (*s.scoring.NAMES,*s.CONTROLS):
            a["mode/"+k] = np.zeros(sh,dtype="u1")
            a["cost/"+k] = np.zeros(sh,dtype="u1")
        a["mode/active1"][:] = 1
        a["cost/active1"][:] = 1
        with threadpool_limits(limits=1):
            report = s.score(a,y)
        row = report["prices"][1]
        self.assertEqual(row["changed_modes"],480)
        self.assertEqual(row["contrasts"]["b0"]["utility_pp"],100*(1-1/16)/64)
        self.assertEqual(report["gates"],dict(positive_at_sixteenth=True,quarter_at_sixteenth=True,
                                              fixed_at_one=False,controls_at_one=False))
        a["cost/stump"][:] = 1
        with self.assertRaises(ValueError):
            s.score(a,y)
        with self.assertRaises(ValueError):
            s.score(a,y+49)

    def test_gate_requires_both_bounds(self):
        for lo1,lo2 in ((0.,.2),(.2,0.),(-.1,.2),(.2,.2)):
            row = dict(utility_pp=.25,ci95_pp=[lo1,.5],fits_ci95_pp=[lo2,.5])
            self.assertEqual(s._passes(row,.25),min(lo1,lo2)>0)
            self.assertFalse(s._passes(row,.2501))
