import unittest

import numpy as np
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from drift_study import retest
from gdm_estimators.structural import StructuralChannelSwitch, inspect_structure


class TestStructure(unittest.TestCase):
    def test_gain_under_clean_isolated_impulse_and_rewire(self):
        eye = np.eye(11)
        bank = eye + .3*np.roll(eye,1,axis=1)
        other = eye + .3*np.roll(eye,2,axis=1)
        def inspect(e):
            return inspect_structure(e, np.linalg.inv(bank), np.full(11,.3), 1., True)
        result = inspect(5*bank[:8])
        self.assertAlmostEqual(result.gain, 12/12.01)
        self.assertEqual((result.alarm,result.mode), (False,"full"))
        self.assertEqual(inspect(5*other[:8]).mode,"context")
        self.assertEqual(inspect(0*other[:8]).mode,"raw")

    def test_high_noise_is_never_passed_on_alert(self):
        x = np.full((8, 24), 20.)
        for coupled in (True,False):
            d = inspect_structure(x,np.eye(24),np.zeros(24),.4,coupled)
            self.assertTrue(d.alarm)
            self.assertEqual(d.mode, "context")

    def test_no_future_information(self):
        rng = np.random.default_rng(77)
        z = rng.normal(size=(1920,13))
        z = (z-z.mean(1,keepdims=True))/z.std(1,keepdims=True)
        cal, panels = retest.generate(z, "food", 1)
        _, altered = retest.generate(np.vstack((z[:1280],-z[1280:])), "food", 1)
        for k in retest.PANELS:
            np.testing.assert_array_equal(panels[k]["probe_x"], altered[k]["probe_x"])
        np.testing.assert_array_equal(np.bincount(panels["main"]["states"]), [8,2,2,2,2])
        with threadpool_limits(limits=1):
            model = clone(StructuralChannelSwitch()).fit(cal, z[:1280])
            p = panels["main"]
            data,_ = retest.actions(model,p["probe_x"],p["probe_z"])
            for i, mode in enumerate(data["mode/v2"]):
                d = model.observe(p["probe_x"][i],p["probe_z"][i])
                self.assertEqual(d.mode, retest.MODES[mode])
                self.assertEqual(d.alarm, data["struct/v2"][i,3])
                q = p["query"][i]
                np.testing.assert_array_equal(model.transform(q), retest.ex._models(model,q)[mode])

    def test_whole_retest_fixture(self):
        rng = np.random.default_rng(31)
        z = rng.normal(size=(1920,9))
        z = (z-z.mean(1,keepdims=True))/z.std(1,keepdims=True)
        batch = retest.work(("letters", 2, dict(z=z,ids=np.arange(640))))
        self.assertEqual(len(batch),6)
        for data,info in batch.values():
            self.assertEqual(data["mode/v2"].shape,(16,))
            self.assertEqual(data["pred/v2"].shape,(16,40))
            self.assertGreater(info["parameter_bytes"], 0)
