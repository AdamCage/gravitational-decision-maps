import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from drift_study import lock, outcomes


class LockTests(unittest.TestCase):
    def test_require_propagated_probe_digest_and_alignment(self):
        z = np.random.default_rng(42).normal(size=(1280+32, 4))
        cal = z[:1280]
        q = z[1280:].reshape(16, 2, -1)
        probes = z[:128].reshape(16, 8, -1)
        p = dict(states=np.zeros(16), probe_x=probes, probe_z=probes, query=q)
        d = {"states":p["states"], "pred/raw":q.argmax(2), "clean":q.argmax(2),
             "error/raw":np.zeros((16,2)), "probe_hits":np.full((16,3),8),
             "probe_mae":np.zeros((16,3))}
        info = dict(inputs=lock.ex._fingerprints(cal,z,p))
        lock._raw_check(d,info,cal,z,p)
        d["probe_hits"][1,2] -= 1
        with self.assertRaisesRegex(ValueError, "Probe reference"):
            lock._raw_check(d,info,cal,z,p)
        with self.assertRaisesRegex(ValueError, "Input digests"):
            lock._raw_check(d,info,cal,z,dict(p, query=q[::-1]))

    def test_joint_rule(self):
        results = {tag:dict(passed=dict(detection=True, fixed=True, selectors=False))
                   for tag in lock.ex.roster()}
        results["food_meter"]["passed"]["detection"] = False
        results["external_main"]["passed"]["fixed"] = False
        r = outcomes.summarise(results)
        self.assertEqual(r["measurement"]["passed"], dict(detection=False,fixed=True,selectors=False))
        self.assertEqual(r["simulation"]["passed"], dict(detection=True,fixed=False,selectors=False))

    def test_scoring_requires_lock(self):
        with patch.object(outcomes.lock,"verify",side_effect=ValueError("not bound")), \
                patch.object(outcomes.sources,"test_targets",side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError,"not bound"):
                outcomes.evaluate(write=True)

    def test_reject_reordered_external_labels(self):
        ids = np.arange(20).reshape(5,4)
        src = dict(ids=ids,hashes=ids*11)
        with tempfile.TemporaryDirectory() as work, patch.object(outcomes.ex,"source_data",return_value=src):
            folder = Path(work)
            np.savez(folder/"targets.npz", ids=ids[::-1],labels=ids,hashes=ids*11)
            with self.assertRaisesRegex(ValueError, "order"):
                outcomes._external(folder,False,False)
