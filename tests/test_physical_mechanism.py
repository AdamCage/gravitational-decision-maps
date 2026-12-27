import unittest
import numpy as np

from physical_study.mechanism import relative_error


class ProjectionTest(unittest.TestCase):
    def test_explicit_inverses(self):
        z = np.array([[1.,-1.,0.]]*4)
        x = z+[[3.,0.,0.],[2.,-2.,0.],[2.,2.,1.],[0.,0.,0.]]
        bank = np.array([[1.,0.,0.],[.3,.7,0.]])
        best,proj = relative_error(x,z,bank)
        self.assertTrue(np.isnan(best[-1]) and np.isnan(proj[-1]))
        for row,target,b,p in zip(x[:-1],z,best,proj):
            e = row-target
            residual = min(np.linalg.norm(e-row.sum()*v) for v in bank)
            distance = min(np.linalg.norm(e-v*(v@e)/(v@v)) for v in bank)
            self.assertAlmostEqual(b,residual/np.linalg.norm(e))
            self.assertAlmostEqual(p,distance/np.linalg.norm(e))
            self.assertLessEqual(p,b+1e-12)

    def test_missing_directions(self):
        best,proj = relative_error(np.eye(3),np.zeros((3,3)),np.empty((0,3)))
        np.testing.assert_array_equal(best,np.ones(3))
        np.testing.assert_array_equal(proj,best)
