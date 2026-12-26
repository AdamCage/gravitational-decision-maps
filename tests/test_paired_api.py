from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from gdm_estimators.repair import PairedScoreRepair, encode_scores
from paired_study.channels import templates,observe
from paired_study.profiles import learn,shell


class RepairInterface(unittest.TestCase):
    def setUp(self):
        raw = np.random.default_rng(128).normal(size=(330,9))
        self.z=encode_scores(raw)
        self.x=observe(self.z,templates(9,583),795)
        self.model=PairedScoreRepair().fit(self.x[:200],self.z[:200])

    def test_exact_parity_with_frozen_rule(self):
        expected=shell(learn(self.x[:200],self.z[:200]))
        q=self.x[200:]
        np.testing.assert_array_equal(expected(q),self.model.transform(q))
        np.testing.assert_array_equal(expected(q).argmax(1),self.model.predict(q))
        for row,p in zip(q,self.model.predict(q)):
            self.assertEqual(self.model.predict(row[None])[0],p)
        self.assertEqual(self.model.n_profiles_,9)
        self.assertEqual(self.model.parameter_bytes_,expected.size)

    def test_portable_bank_round_trip(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/"weights.npz"
            self.model.save(p)
            other=PairedScoreRepair.load(p)
            np.testing.assert_array_equal(other.transform(self.x),self.model.transform(self.x))
            self.assertEqual(other.n_pairs_,200)
            np.savez(p,format_version=1,bank=np.ones((7,7)),cutoff=0.,threshold=.1,pairs=8)
            with self.assertRaises(ValueError):
                PairedScoreRepair.load(p)

    def test_conditions(self):
        with self.assertRaises(NotFittedError):
            clone(self.model).predict(self.x)
        with self.assertRaises(ValueError):
            encode_scores(np.ones((3,4)))
        for x,t in ((self.x,self.z+1),(self.x,self.z[:-1]),(self.x,np.arange(len(self.x)))):
            with self.assertRaises(ValueError):
                PairedScoreRepair().fit(x,t)
        with self.assertRaises(ValueError):
            self.model.predict(self.x[:,:3])
        no_change=PairedScoreRepair().fit(self.z,self.z)
        self.assertEqual(no_change.n_profiles_,0)
        np.testing.assert_array_equal(no_change.transform(self.x),self.x)
