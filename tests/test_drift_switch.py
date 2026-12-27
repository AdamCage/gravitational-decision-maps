import pickle
import unittest

import numpy as np
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from drift_study.pilot import fixture
from gdm_estimators.switching import ScoreChannelSwitch, _features, _p_value


class Switching(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.z, cls.cases = fixture(32)

    def setUp(self):
        self.model.reset()

    def test_api_and_validation(self):
        model = clone(self.model)
        with self.assertRaises(NotFittedError):
            model.predict(self.z)
        with self.assertRaises(ValueError):
            model.fit(self.z[:20], self.z[:20])
        with self.assertRaises(ValueError):
            model.set_params(alpha=1).fit(self.z, self.z)
        for z in (self.z[:3], self.z[:8]+.2, self.z[:8, 1:], self.z[:8]*np.nan):
            with self.assertRaises(ValueError):
                self.model.observe(self.z[:8], z)
        self.assertEqual(self.model.windows_, 0)

    def test_detector_has_finite_sample_correction(self):
        scores = np.arange(32)
        self.assertEqual(_p_value(scores, 31), 2/33)
        self.assertEqual(_p_value(scores, 32), 1/33)
        self.assertEqual(_p_value(scores, 0), 1.)
        for n in (1, 2, 4, 8):
            self.assertEqual(self.model.reference_[n].shape, (256//n, 2))
            self.assertEqual(self.model.inspect(self.z[:n], self.z[:n]).probes, n)
        self.assertEqual(self.model.windows_, 0)

    def test_gain_distinguishes_equal_energy_wiring(self):
        true = np.eye(12)+.3*np.roll(np.eye(12), 1, axis=1)
        other = np.eye(12)+.3*np.roll(np.eye(12), 2, axis=1)
        a, b = [_features(e, np.linalg.inv(true))[0] for e in (true,other)]
        np.testing.assert_allclose(a[:,1:], b[:,1:])
        self.assertGreater(a[:,0].min(), 0.)
        self.assertLess(b[:,0].max(), 0.)

    def test_switch_reset_and_predict(self):
        m = self.model
        for key in ("axes", "noise", "stable"):
            x = self.cases[key]
            decision = m.observe(x[:8], self.z[:8])
            chosen = {"axes":"context","noise":"raw","stable":"full"}[key]
            self.assertEqual(decision.mode, chosen)
            values = x[8:19]
            expected = (values if chosen == "raw" else
                        getattr(m, chosen+"_").transform(values))
            np.testing.assert_array_equal(m.transform(values), expected)
            np.testing.assert_array_equal(m.predict(values), expected.argmax(1))
            self.assertEqual(m.last_decision_, decision)
            self.assertEqual(m.parameter_bytes_, len(pickle.dumps(m, protocol=5)))
        self.assertEqual((m.windows_, m.switches_), (3,3))
        m.reset()
        self.assertEqual((m.windows_, m.switches_, m.mode_), (0,0,"full"))

    def test_batch_and_probes_are_separate(self):
        m = self.model
        q = self.z[:24].copy()
        m.observe(self.cases["weak"][:8], self.z[:8])
        y = m.transform(q)
        self.assertFalse(np.shares_memory(y,q))
        np.testing.assert_array_equal(q, y)
        before = m.last_decision_
        m.predict(q[::-1] + 8)
        self.assertEqual(m.last_decision_, before)
        self.assertEqual(m.windows_, 1)

    def test_pure_monitor_has_no_memory_of_previous_runs(self):
        m = self.model
        x = self.cases["other"][:8]
        again = m.inspect(x, self.z[:8])
        m.observe(self.cases["weak"][:8], self.z[:8])
        self.assertEqual(again, m.observe(x, self.z[:8]))
        self.assertEqual(m.inspect(x,self.z[:8],energy_only=True).component, "log_rms")
