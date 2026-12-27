import unittest

import numpy as np

from utility_study import design as d


class Streams(unittest.TestCase):
    def test_schedules(self):
        for s in d.TASKS:
            for i in range(5):
                np.testing.assert_array_equal(np.bincount(d.schedule(s,i)),[8,2,2,2,2])
                probes = np.stack([d.probes(s,i,b) for b in (True,False)])
                self.assertEqual(len(np.unique(probes)),256)
                self.assertTrue(probes.min()>=0 and probes.max()<d.FIT)

    def test_panels(self):
        z = np.random.default_rng(42).normal(size=(2304,17))
        args = z[:1280],z[1280:],"letters",0
        dev = d.panels(*args,True)
        test = d.panels(*args,False)
        self.assertEqual(tuple(dev),d.STATES)
        self.assertEqual(tuple(test),d.PANELS)
        main = test["main"]
        lag = test["lag"]
        np.testing.assert_array_equal(main["probe_x"],lag["probe_x"])
        np.testing.assert_array_equal(main["query"][:,32:],lag["query"][:,32:])
        self.assertFalse(np.array_equal(main["query"],lag["query"]))
        for p in (dev,test):
            for row in p.values():
                self.assertEqual(row["query"].shape,(16,64,17))
                self.assertEqual(row["probe_x"].shape,(16,8,17))
                self.assertEqual(row["probe_z"].shape,(16,8,17))
        self.assertFalse(np.array_equal(dev["stable"]["query"],test["stable"]["query"]))
        with self.assertRaises(ValueError):
            d.calibration(z,"letters",0,False)
