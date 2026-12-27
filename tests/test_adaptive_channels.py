import unittest
import numpy as np
from adaptive_study import channels as c


class Channels(unittest.TestCase):
    def test_positions_and_balance(self):
        for kind,n in (("multiple",c.QUERY),("mixed",c.CAL)):
            k = c.counts(n,c.stream("letters",0,2),kind)
            x = c.transmit(np.zeros((n,47)),np.eye(47),k,c.stream("letters",0,3))
            np.testing.assert_array_equal(np.count_nonzero(x,axis=1),k)
            for block in k.reshape(-1,32):
                hist = [0,0,8,8,8,0,8] if kind=="multiple" else [4,4,6,6,6,0,6]
                self.assertEqual(np.bincount(block).tolist(),hist)

    def test_reproducibility(self):
        z = np.zeros((c.CAL+c.QUERY,26))
        a,t,k = c.simulate(z,"external",1)
        self.assertEqual(tuple(t),c.CONDITIONS)
        b,u,m = c.simulate(z,"external",1)
        np.testing.assert_array_equal(a,b)
        for key in t:
            np.testing.assert_array_equal(t[key],u[key])
        self.assertFalse(np.array_equal(a,c.simulate(z,"external",2)[0]))
        self.assertFalse(np.array_equal(a,c.simulate(z,"letters",1)[0]))
        np.testing.assert_array_equal(k["multiple"],np.count_nonzero(t["axes"],axis=1))
        self.assertTrue(np.all(t["mixed"][m["mixed"]==0]==0))
        self.assertTrue(np.all(t["clean"]==0))
        self.assertFalse(np.array_equal(t["multiple"],t["rewired"]))

    def test_rejections(self):
        with self.assertRaises(ValueError):
            c.wiring(5,np.random.default_rng(42))
        with self.assertRaises(ValueError):
            c.counts(31,c.stream("food",0,4),"multiple")
        with self.assertRaises(ValueError):
            c.simulate(np.ones((512,10)),"letters",0)
        with self.assertRaises(ValueError):
            c.stream("external",6,4)
