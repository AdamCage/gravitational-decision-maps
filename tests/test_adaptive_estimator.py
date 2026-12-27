import pickle
import unittest

import numpy as np
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from gdm_estimators import encode_scores
from gdm_estimators.adaptive import AdaptiveScoreRepair, _project, _response, _apply


def sample(n=420):
    rng = np.random.default_rng(411)
    z = encode_scores(np.eye(12)[rng.integers(12,size=n)]*4+rng.normal(0,.35,(n,12)))
    bank = np.eye(12)+.25*np.roll(np.eye(12),1,axis=1)
    pairs = np.argsort(rng.random((n,12)),axis=1)[:,:2]
    amp = rng.choice([-1.,1.],size=(n,2))*rng.uniform(4.5,8.,(n,2))
    x = z+np.einsum("ni,nij->nj",amp,bank[pairs])
    return x,z


class TestAdaptive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        x,z = sample(960)
        cls.model = AdaptiveScoreRepair().fit(x[:384],z[:384])
        cls.x,cls.z = x[384:],z[384:]

    def test_dictionary(self):
        e = np.tile(np.eye(6)+.25*np.roll(np.eye(6),1,axis=1),(10,1))
        e[0] += 100.
        expected = e[-6:]
        np.testing.assert_allclose(_response(e),expected)
        np.testing.assert_array_equal(_response(e[:3]),np.eye(6))
        np.testing.assert_array_equal(_response(np.ones((8,6))),np.eye(6))

    def test_projection(self):
        mean = np.array([[0.,3.,5.,1.],[2.,1.,0.,0.],[1.,2.,3.,4.]])
        out = _project(mean,np.array([0,0,1]))
        np.testing.assert_array_equal(out.argmax(1),[0,0,1])
        np.testing.assert_allclose(out[0],[8/3,8/3,8/3,1],atol=2e-8)
        np.testing.assert_allclose(out[1],mean[1])
        np.testing.assert_allclose(out[2],[1,3,3,3],atol=2e-8)

    def test_simultaneous_improvement_and_clean_guard(self):
        before = self.x.copy()
        repaired,skip = self.model.restore(self.x)
        self.assertGreater((repaired.argmax(1)==self.z.argmax(1)).mean(),.75)
        self.assertLess(np.linalg.norm(repaired-self.z),np.linalg.norm(self.x-self.z))
        np.testing.assert_array_equal(repaired[skip],self.x[skip])
        np.testing.assert_array_equal(self.x,before)
        self.assertLessEqual(self.model.parameter_bytes_,1<<20)
        for q in (self.z,self.z.astype("f2").astype("f8")):
            out,skip = self.model.restore(q)
            self.assertTrue(skip.all())
            np.testing.assert_array_equal(out,q)

    def test_low_confidence_policy(self):
        x = np.array([[2.,.2,.1],[3.,5.,0.]])
        a = np.array([[0.,1.,1.01],[0.,1.,1.01]])
        out,mask = _apply(x,a,a,0.,.1)
        np.testing.assert_array_equal(mask,[False,False])
        x[0,0] = 1.
        out,mask = _apply(x,a,a,0.,.1)
        np.testing.assert_array_equal(mask,[True,False])
        np.testing.assert_array_equal(out[0],x[0])
        self.assertFalse(_apply(x,a,a,0.,.1,guard=False)[1].any())

    def test_independent_rows(self):
        ix = np.array([3,5,0,574,29,116])
        pred = self.model.transform(self.x)[ix]
        np.testing.assert_allclose(pred,self.model.transform(self.x[ix]),atol=1e-10)
        np.testing.assert_array_equal(pred.argmax(1),self.model.predict(self.x[ix]))
        local = pickle.loads(pickle.dumps(self.model,protocol=5))
        np.testing.assert_allclose(local.transform(self.x[ix]),pred)
        self.assertEqual(self.model.n_pairs_,307)
        self.assertEqual(self.model.n_validation_,77)
        with self.assertRaises(NotFittedError):
            clone(self.model).transform(self.x[ix])

    def test_validation_does_not_fit_features(self):
        x,z = sample(212)
        a = AdaptiveScoreRepair().fit(x[:160],z[:160],validation=(x[160:],z[160:]))
        b = AdaptiveScoreRepair().fit(x[:160],z[:160],validation=(x[160:],z[160:][::-1]))
        np.testing.assert_array_equal(a.context_.bank,b.context_.bank)
        for left,right in zip(a._components(x[:8]),b._components(x[:8])):
            np.testing.assert_array_equal(left,right)

    def test_contract(self):
        for x in (self.x[0],self.x[:,:3],self.x[:0],self.x*1e14,np.full_like(self.x,np.nan)):
            with self.assertRaises(ValueError):
                self.model.predict(x)
        for z in (self.z.argmax(1),self.z+1.,self.z*3.,self.z[:10]):
            with self.assertRaises(ValueError):
                AdaptiveScoreRepair().fit(self.x,z)
        with self.assertRaises(ValueError):
            AdaptiveScoreRepair().fit(self.x[:32],self.z[:32])
