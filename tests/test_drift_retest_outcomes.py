from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from drift_study import retest_outcomes as ro


class RetestLock(unittest.TestCase):
    def test_require_lock_first(self):
        with patch.object(ro,"verify",side_effect=ValueError("not bound")), \
                patch.object(ro.retest_sources,"test_targets",side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError,"not bound"):
                ro.evaluate(write=True)

    def test_corrupted_gain_is_rejected(self):
        zeros = np.zeros((1024,6))
        info = dict(coupled=0,reference_rms=0.,side_sha256=ro.feature_digest(np.eye(6)))
        panel = dict(probe_x=zeros[:8][None],probe_z=zeros[:8][None])
        data = {"struct/"+k:np.array([[0.,1.,0.,0.]]) for k in ro.rt.BUDGET}
        with patch.object(ro.lock, "_raw_check"):
            ro._replay_probes(data,info,zeros,zeros,panel)
            data["struct/v2"][0,0] += .01
            with self.assertRaisesRegex(ValueError,"structural diagnostics"):
                ro._replay_probes(data,info,zeros,zeros,panel)

    def test_distinct_fields(self):
        attrs = ro._keys()
        self.assertIn("clean_v2",attrs)
        for k in ("v2","v2_1","v2_2","v2_4"):
            for prefix in ("struct/","mode/","pred/","error/"):
                self.assertIn(prefix+k,attrs)
        self.assertNotIn("labels",attrs)

    def test_reject_reordered_targets(self):
        ids = np.arange(20).reshape(5,4)
        src = dict(ids=ids,hashes=ids*11)
        with tempfile.TemporaryDirectory() as work, patch.object(ro.rt,"source_data",return_value=src):
            folder = Path(work)
            np.savez(folder/"targets.npz", ids=ids,labels=ids,hashes=ids[::-1]*11)
            with self.assertRaisesRegex(ValueError,"order"):
                ro._targets(folder,False,False)
