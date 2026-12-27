import tempfile
from pathlib import Path
import unittest

import numpy as np

from physical_study.radio_sensitivity import reweight
from physical_study.refit_radio import inputs
from physical_study.common import frames


class ReproductionTest(unittest.TestCase):
    def test_group_reweighting(self):
        self.assertEqual(reweight([-2]*5, 200),[-1.,-1.])
        lo,hi = reweight([-2,-1,0,1,2],200)
        self.assertAlmostEqual(lo,-hi)
        self.assertLess(lo,0)
        with self.assertRaises(ValueError):
            reweight([1,1],1)

    def test_archived_slices_only(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            rng = np.random.default_rng(433)
            def scores(n):
                z = rng.normal(size=(n,47))
                return (z-z.mean(1,keepdims=True))/z.std(1,keepdims=True)
            z = scores(5*2400).reshape(5,2400,47)
            x = np.concatenate((z[0,:1280],scores(1024)))[None,:,:]
            def save(tag, v, off):
                shape = (len(v),v.shape[1]-1280)
                ids = np.arange(off,off+np.prod(shape)).reshape(shape)
                np.savez(folder/(tag+".npz"),**{"source/z":v,"ids":ids,
                                                "labels":(ids%47).astype(np.uint8)})
            save("arof_7_matched",z,5120)
            save("pluto_15_matched",x,13120)
            data = inputs(folder)
            np.testing.assert_array_equal(frames(data,4,1120,5120)[0],z[4])
            np.testing.assert_array_equal(frames(data,0,1024,13120)[0],x[0])
            with self.assertRaises(ValueError):
                frames(data,0,1024,0)
            x[0,0] *= -1
            save("pluto_15_matched",x,13120)
            with self.assertRaises(ValueError):
                inputs(folder)
