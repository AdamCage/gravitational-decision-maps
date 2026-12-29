"""Audit integer enumeration, independent slot resets and portable model replay."""
from collections import Counter
import contextlib
from fractions import Fraction as F
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from gdm_estimators.portable import PacketSnapshot
from placement_study import independent as alt, stability, models, risk, study


class FiniteRiskTests(unittest.TestCase):
    def test_exact_enumeration_with_shared_histograms(self):
        # If both people's histograms are equal, identity is hidden. Counting by ID
        # inside the contextual oracle would incorrectly give full marks.
        a = dict(people=np.array([1,2]),sizes=np.array([1,3]),
                 query=np.tile([0,1,1],(4,1)),history=np.zeros((2,64,3),int),
                 tables=np.zeros((2,9,6,64),int),codec_query=np.zeros((4,11,3),int),
                 codec_pred=np.zeros((2,11,6,64),int),early=np.zeros((2,6,64),int),
                 suffix=np.zeros((4,3),int),short=np.zeros((2,6,64),int),
                 medium=np.zeros((2,6,64),int),index=np.arange(4),later_index=np.arange(4))
        labels = np.array([0,1,1,1])
        main,_,_=risk.exact(a,labels,labels)
        for k,v in alt.fold(a,labels).items():
            self.assertEqual(main[k],v,k)
        self.assertEqual(main["roster"],F(1,2))
        self.assertEqual(main["oracle_history"],F(1,2))
        self.assertEqual(main["oracle_single"],F(1,2))
        self.assertEqual(main["oracle_user"],1)
        # One different symbol reveals the person through the histogram.
        a["history"][1,0,0]=1
        updated,_,_=risk.exact(a,labels,labels)
        self.assertEqual(updated["oracle_history"],1)

    def test_both_implementations(self):
        with patch.object(risk,"load",side_effect=AssertionError("network")):
            rep=risk.evaluate(study.OUT)
        self.assertEqual(rep,json.loads((study.OUT/"metrics.json").read_bytes()))
        cert=alt.verify()
        self.assertEqual(cert,json.loads((study.OUT/"exact.json").read_bytes()))
        self.assertEqual(F(cert["dsads"]["sensitivity"]["initial_gain"]),F(-1,2152))
        self.assertGreater(F(cert["mhealth"]["sensitivity"]["initial_gain"]),F(46,1000))
        for source in rep.values():
            self.assertFalse(source["checks"]["receiver"])
            self.assertFalse(source["checks"]["encoder"])
            for fold in source["folds"].values():
                for person in fold["people"].values():
                    self.assertGreater(person["roster"],person["single"])

    def test_sharp_joint_shift(self):
        report=stability.example()
        self.assertEqual(report,json.loads((study.OUT/"sharpness.json").read_bytes()))
        d=report["rational"]
        self.assertEqual(F(d["tv"]),F(1,100))
        self.assertGreater(F(d["sharp_gain"]),F(1,200))
        self.assertEqual(F(d["initial"])-F(d["oracle"])-F(1,50),F(d["sharp_gain"]))
        key=(0,(0,1),12)
        with self.assertRaises(ValueError):
            stability.perturb(Counter({(key,0):3}),{key:0},F(1,100))

    def test_seal_record(self):
        with tempfile.TemporaryDirectory() as work:
            root=Path(work)
            study.lock(root,True)
            (root/"lock.json").write_text("{}")
            with self.assertRaisesRegex(ValueError,"Protocol"):
                study.lock(root)
            with self.assertRaises(FileExistsError):
                study.lock(root,True)


class SnapshotTests(unittest.TestCase):
    def test_replay(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(models.verify(),67938)

    def test_invalid_export(self):
        p=models.MODELS/"mhealth_0.npz"
        with np.load(p) as data:
            original=dict(data)
        for key in ("children","split","threshold","symbols","atlas"):
            bad={k:v.copy() for k,v in original.items()}
            bad[key].flat[0]=0 if key=="children" else (-7 if key!="threshold" else np.inf)
            with self.assertRaises(ValueError,msg=key):
                PacketSnapshot(**bad)
        model=PacketSnapshot.load(p)
        with self.assertRaises(ValueError):
            model.encode(np.zeros((16,101,3)))
        with self.assertRaises(ValueError):
            model.predict([[4,0,1]])


if __name__=="__main__":
    unittest.main()
