import unittest
from unittest.mock import patch

import numpy as np

from adaptive_study import experiment as e


class TestPlan(unittest.TestCase):
    def test_rosters(self):
        names = [e.roster(kind) for kind in e.FAMILIES]
        self.assertEqual(list(map(len,names)),[21,18,2])
        self.assertEqual(len(set().union(*names)),41)
        self.assertEqual(names[0]["external_multiple"],("external","multiple"))

    def test_reject_targets(self):
        with self.assertRaises(ValueError):
            e.work(("sim","external",dict(labels=[1])))

    def test_record_selection(self):
        x = np.arange(10)
        event = dict(z=x,rep=0,ids=x,labels=x,test=x,x=x)
        with patch.object(e.measurements,"runs",return_value=iter([event])):
            row = next(e._synthetic("letters",None))
        self.assertEqual(set(row),{"z","ids","rep"})
        with patch.object(e.measurements,"runs",return_value=iter([event.copy()])):
            _,_,entry = next(e.jobs("archive"))
        self.assertNotIn("labels",entry)

    def test_bounds(self):
        np.testing.assert_array_equal(e._reject(np.array([[4.,1.,0.],[-1.,0.,1.]])),[1,2])
        x = np.eye(4)
        self.assertEqual(e._loss(x,2*x)["multiple"],0)
        self.assertEqual(e._loss(x,x+1)["multiple"],4)
