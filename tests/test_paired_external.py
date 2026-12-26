"""No external data, network, GPU or optional JIT compiler."""
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from paired_study.channels import templates,observe
from paired_study.controls import train
from paired_study.external import contrast,inputs
from paired_study.letters import descriptor
from paired_study.profiles import standardize
from paired_study.runtime import fast,sparse_top1


class ProfileValidation(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(42)
        limits=threadpool_limits(limits=1)
        self.addCleanup(limits.restore_original_limits)

    def test_shortlist_matches_recomputed_teacher_hits(self):
        t=standardize(self.rng.normal(size=(500,11)))
        x=observe(t,templates(11,121),234)
        arms,best,_=train(x[:256],t[:256],x[256:],t[256:],761)
        keys={}
        for name,entry in arms.items():
            hits=np.sum(entry.predict(x[256:]).argmax(1)==t[256:].argmax(1))
            self.assertEqual(hits,entry.hits)
            labels,size=fast(arms,name,sparse_top1)
            np.testing.assert_array_equal(labels(x),entry.predict(x).argmax(1))
            self.assertGreaterEqual(size,0)
            if name!="profile":
                keys[name]=(hits,-entry.size)
        self.assertEqual(best,max(keys,key=keys.get))

    def test_cluster_bootstrap(self):
        y=np.repeat(np.arange(5),25)
        a=np.tile(y,(5,1))
        b=a.copy()
        b[:2]+=1
        stats=contrast(a,b,y)
        self.assertAlmostEqual(stats["delta_pp"],40)
        self.assertEqual(stats["ci95_pp"],[40.,40.])
        self.assertEqual(stats["wins"],250)

    def test_train_isolated_from_target_and_calibration_labels(self):
        a,b=6900,590
        data=dict(x_train=self.rng.normal(size=(a,12)),x_test=self.rng.normal(size=(b,12)),
                  y_train=np.arange(a)%7,sha_train=np.arange(a),sha_test=np.arange(a,a+b))
        idx,t,q=inputs(data)
        self.assertEqual(len(np.unique(idx)),6400)
        data["y_train"][idx]=-50
        _,u,r=inputs(data)
        np.testing.assert_array_equal(t,u)
        np.testing.assert_array_equal(q,r)
        data["sha_test"][1]=1
        with self.assertRaises(ValueError):
            inputs(data)

    def test_descriptor_does_not_pool_images(self):
        x=self.rng.integers(0,256,(5,28,28),dtype=np.uint8)
        f=descriptor(x)
        self.assertEqual(f.shape,(5,441))
        np.testing.assert_array_equal(f[1],descriptor(x[1:2])[0])
        self.assertTrue(np.all(np.isfinite(descriptor(x*0))))
