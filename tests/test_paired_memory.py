import unittest
import warnings

import numpy as np
from scipy.special import softmax
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from paired_study.memory import Affine, Memory, combine, contrasts, ridge_path, unit
from paired_study.development import choices, compare


class PairedMemoryTests(unittest.TestCase):
    def setUp(self):
        self.r = np.random.default_rng(42)
        self.x = self.r.normal(size=(27,7))
        self.y = contrasts(self.r.normal(size=(27,5)))
        self.w = Affine(contrasts(self.r.normal(size=(7,5))),np.zeros(5))
        limits = threadpool_limits(limits=1)
        self.addCleanup(limits.restore_original_limits)

    def test_press_including_unpenalized_intercept(self):
        for a,g,e in ridge_path(self.x,self.y,self.w,[.05,1]):
            n = len(self.x)
            for i in range(n):
                train = np.arange(n)!=i
                _, deleted, _ = next(ridge_path(self.x[train],self.y[train],self.w,[a*n/(n-1)]))
                np.testing.assert_allclose(e[i],self.y[i]-deleted(self.x[i]),atol=1e-10)

    def test_error_bound(self):
        q = self.r.normal(size=(55,7))
        for grouping in ("keys","joint","rivals"):
            for count,rank in [(1,1),(10,3),(27,5)]:
                m = Memory.fit(self.x,self.y,self.w(self.x),count,rank,grouping)
                dist = unit(q-m.mean)[:,None]-unit(self.x-m.mean)
                for gamma in (.01,.5,20.):
                    exact = softmax(-gamma*(dist**2).sum(2)/2,axis=1) @ self.y
                    approx,_,n = m.evaluate(q,gamma)
                    self.assertTrue(np.all(abs(exact-approx)<=m.static_error(q,gamma)+1e-11))
                    self.assertTrue(np.all((n>=1-1e-12)&(n<=27+1e-12)))
                    if count==27:
                        np.testing.assert_allclose(approx,exact,atol=1e-11)

    def test_constant_design_and_invalid_options(self):
        x = self.x*0
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore",category=ConvergenceWarning)
            m = Memory.fit(x,self.y,self.w(x),4,5)
        self.assertEqual(len(m.keys),1)
        for j in range(3):
            y,_,n = m.evaluate(x,7,j)
            np.testing.assert_allclose(y,np.broadcast_to(self.y.mean(0),y.shape),atol=1e-13)
            np.testing.assert_allclose(n,27.)
        for gamma,j in [(-1.,0),(np.nan,1),(3.,3)]:
            with self.assertRaises(ValueError):
                m.evaluate(x,gamma,j)
        with self.assertRaises(ValueError):
            next(ridge_path(self.x,self.y,self.w,[0]))

    def test_batch_invariance(self):
        m = Memory.fit(self.x,self.y,self.w(self.x),8,3)
        for j in range(3):
            def predict(x):
                return combine(self.w(x),m.evaluate(x,2.,j),.5,1.)
            np.testing.assert_allclose(predict(self.x),np.vstack([predict(x[None]) for x in self.x]),atol=1e-10)

    def test_guard_and_paired_direction(self):
        g = np.array([[0.,2.]]*3)
        delta = np.array([[4.,0.]]*3)
        result = combine(g,(delta,np.array([0.,2.,1.]),np.array([3,5,4])),1.,1.)
        np.testing.assert_array_equal(result,[g[0],g[1],[4.,2.]])
        a = compare(np.array([1,0,1]),np.array([0,1,1]),np.array([1,0,0]),42)
        self.assertEqual((a["wins"],a["losses"]),(2,0))

    def test_validation_hits_match_selected_callable(self):
        x = self.r.normal(size=(150,7))
        t = self.w(x)+contrasts(self.r.normal(size=(150,5)))
        options = choices(x,t,self.x,self.y,self.w,4,full=False)
        for (hits,_),_,predict in options.values():
            self.assertEqual(hits,np.sum(predict(self.x).argmax(1)==self.y.argmax(1)))
