import unittest
from unittest.mock import patch
import numpy as np
from threadpoolctl import threadpool_limits

from paired_study.profiles import standardize
from physical_study.common import CAL, SEEDS, frames, score, combine
from physical_study.timing import transfers, decode, KIB, standards


class TimingTests(unittest.TestCase):
    def setUp(self):
        self.r=np.random.default_rng(20222)
        one=threadpool_limits(limits=1)
        self.addCleanup(one.restore_original_limits)

    def test_decoding_uses_preamble_only(self):
        z=standardize(self.r.normal(size=(64,11)))
        pre=standards(4096,SEEDS[0]+43)*4+61
        us=4*z+61
        x,q,meta=decode(pre,2*pre,us,z,SEEDS[0])
        np.testing.assert_allclose(x,z,atol=1e-12)
        self.assertLessEqual(np.max(abs(q-z)),.5/(KIB*1024))
        self.assertAlmostEqual(meta["end_slope"],8.)
        us[1,2]+=40
        noisy=decode(pre,pre,us,z,SEEDS[0])[0]
        self.assertAlmostEqual(noisy[1,2]-z[1,2],10.)
        self.assertEqual(np.count_nonzero(noisy!=x),1)

    def test_transfers_preserve_order_and_tail(self):
        class Meter:
            def measure(self,sizes,reverse):
                return sizes*(1 if reverse else 2),len(sizes)
        z=np.linspace(-4,4,517)
        with patch("physical_study.timing.time.sleep"):
            t,wall=transfers(Meter(),z,True)
        np.testing.assert_array_equal(wall,[256,256,5])
        np.testing.assert_allclose(t/(1024*KIB)-11,z,atol=.5/(1024*KIB))

    def test_disjoint_calibration_and_validation(self):
        ds=dict(cal=standardize(self.r.normal(size=(CAL*5,9))).reshape(5,CAL,9),
                test=standardize(self.r.normal(size=(400,9))),test_ids=self.r.permutation(400),
                labels=self.r.integers(0,9,size=400,dtype=np.uint8))
        rows=[]
        for i in [0,1]:
            z,ids,y=frames(ds,i,64)
            x=z.copy()
            if i:
                x[np.arange(len(x)),self.r.integers(9,size=len(x))]+=self.r.uniform(1,6,len(x))
            info,pred,val=score(z,x,z,SEEDS[i])
            self.assertEqual(info["profiles"],i*9)
            np.testing.assert_array_equal(pred["clean"],pred["profile"])
            np.testing.assert_array_equal(pred["clean"],pred["clean_profile"])
            rows.append(dict(info=info,test=pred,val=val,labels=y,ids=ids,blocks=np.arange(64)//8))
        summary,aux=combine(rows)
        self.assertEqual(summary["design"]["rows"],128)
        self.assertEqual(aux["val/teacher"].shape,(2,256))
        with self.assertRaises(ValueError):
            combine([rows[0],rows[0]])
        with self.assertRaises(ValueError):
            frames(ds,4,100)
