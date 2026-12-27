import unittest

import numpy as np
from sklearn.exceptions import NotFittedError

from gdm_estimators import encode_scores
from gdm_estimators.structural import StructuralChannelSwitch
from gdm_estimators.utility import CostAwareRecovery, history, paired_gains, probe_features


class Recovery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(42)
        z = encode_scores(rng.normal(size=(1024,11)))
        x = z+rng.normal(size=z.shape)*.35
        cls.channel = StructuralChannelSwitch().fit(x[:256],z[:256])
        cls.q = x[256:512].reshape(64,4,11)
        cls.px = x[512:].reshape(64,8,11)
        cls.pz = z[512:].reshape(64,8,11)
        cls.f,cls.p,cls.answers = history(cls.channel,cls.q,cls.px,cls.pz)
        cls.policy = CostAwareRecovery().fit(cls.f,cls.p,cls.answers,
                    z[256:512].argmax(1).reshape(64,4), np.arange(64)//32)

    def test_features_use_only_exact_prefix(self):
        for j,b in enumerate((1,2,4,8)):
            px,pz = self.px[2,:b],self.pz[2,:b]
            np.testing.assert_array_equal(self.p[2,j],probe_features(self.channel,px,pz))
        with self.assertRaises(ValueError):
            history(self.channel,self.q,self.px[:,:4],self.pz[:,:4])

    def test_live_and_logged_decisions(self):
        for i in range(4):
            q = self.q[i]
            scores,d = self.policy.recover(self.channel,q,
                        lambda b: (self.px[i,:b],self.pz[i,:b]),price=0.)
            j = ("full","context","raw").index(d.mode)
            np.testing.assert_array_equal(scores.argmax(1),self.answers[i,j])
            self.assertEqual(self.channel.windows_,0)
            self.assertEqual(d.action_gains[0],0.)
        self.assertGreater(self.policy.parameter_bytes_,0)

    def test_gains_use_actual_labels(self):
        y = np.array([[1,2,3,4]])
        predictions = np.array([[[1,2,3,0],[1,2,3,4],[4,3,2,1]]])
        np.testing.assert_array_equal(paired_gains(predictions,y),[[0.,.25,-.75]])
        with self.assertRaises(ValueError):
            paired_gains(predictions,y.astype(float))

    def test_incompatible_requests(self):
        with self.assertRaises(NotFittedError):
            CostAwareRecovery().recover(self.channel,self.q[0])
        with self.assertRaises(ValueError):
            self.policy.recover(self.channel,self.q[0,:2])
        with self.assertRaises(ValueError):
            self.policy.forecast_actions(self.f[0],0,self.p[0,0])
        with self.assertRaises(ValueError):
            self.policy.forecast_actions(self.f[0],1)
        with self.assertRaises(ValueError):
            self.policy.forecast_actions(self.f[0],3,self.p[0,1])
