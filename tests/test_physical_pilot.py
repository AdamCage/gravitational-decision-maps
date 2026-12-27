import hashlib
import json
from pathlib import Path
import unittest

import numpy as np
from physical_study.pilot import calibration,encode,standards

FOLDER=Path(__file__).resolve().parents[1]/"physical_study"/"standards"


class MeterTests(unittest.TestCase):
    def test_rounding(self):
        for d in (47,101):
            z=np.sqrt(d-1)*np.linspace(-1,1,2001)
            code=encode(z,128)
            self.assertTrue(np.all((code>0)&(code<=3*1024**2)))
            self.assertLessEqual(np.max(abs(code/131072.-11-z)),.5/131072.)
        for x in (11.,np.inf,np.nan):
            with self.assertRaises(ValueError):
                encode(np.array([x]),128)

    def test_grid_check(self):
        z=standards(512,333)
        np.testing.assert_allclose(calibration(z,33.+5*z),[5,33],atol=1e-12)
        with self.assertRaises(ArithmeticError):
            calibration(z,100-4*z)

    def test_hardware_standards(self):
        path=FOLDER/"standards.npz"
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                         "3d3c4bb8728d55b24be0bbc1cd579b259d888cdcd5239c8459792b56869e1552")
        report=json.loads(path.with_suffix(".json").read_text())
        self.assertEqual(set(report["series"]),{"h2d32","h2d128","d2h32","d2h128"})
        with np.load(path,allow_pickle=False) as data:
            for k,record in report["series"].items():
                z,times,wall=(data[k+"_"+suffix] for suffix in ("z","us","wall_ns"))
                np.testing.assert_array_equal(z,standards(8192,20417))
                self.assertEqual(times.shape,z.shape)
                self.assertEqual(wall.shape,(32,))
                self.assertTrue((wall>0).all() and (times>=0).all())
                slope,offset=calibration(z[:4096],times[:4096])
                diff=(times[4096:]-offset)/slope-z[4096:]
                self.assertAlmostEqual(wall.sum()*1e-9,record["seconds"])
                self.assertAlmostEqual(slope,record["us_per_unit"])
                self.assertAlmostEqual(offset,record["intercept_us"])
                self.assertAlmostEqual(np.mean(abs(diff)>.25),record["over_quarter"])
                np.testing.assert_allclose(np.percentile(diff,[0,1,25,50,75,99,100]),
                                           record["error_percentiles"],atol=1e-10)
