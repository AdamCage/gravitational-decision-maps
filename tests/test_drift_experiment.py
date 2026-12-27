import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

from drift_study import experiment as ex
from drift_study.pilot import fixture


class ExperimentTests(unittest.TestCase):
    def test_sources_and_roster(self):
        self.assertEqual(len(ex.roster()), 20)
        with self.assertRaises(ValueError):
            ex.inputs("food", 1, dict(z=np.zeros((23,17)), labels=[]))
        with self.assertRaises(ValueError):
            ex._fit(np.empty((1290,10)), np.empty((1290,10)), 3)

    def test_public_interface_and_future_probes(self):
        with threadpool_limits(limits=1):
            model, z, variants = fixture(25)
            z = z[:128].reshape(16, 8, -1)
            x = variants["stable"][:128].copy().reshape(z.shape)
            first, _ = ex.choose(model, x, z)
            x[8:] = variants["axes"][64:128].reshape(x[8:].shape)
            mixed, _ = ex.choose(model, x, z)
            for k, a in first.items():
                np.testing.assert_array_equal(a[:8], mixed[k][:8])
            q = variants["noise"][-32:]
            model.reset()
            for i, decision in enumerate(mixed["mode/switch"]):
                model.observe(x[i], z[i])
                self.assertEqual(model.mode_, ex.MODES[decision])
                np.testing.assert_array_equal(model.predict(q), ex._pred(ex._models(model,q)[decision]))

    def test_run_serialization(self):
        rng = np.random.default_rng(42)
        z = rng.normal(size=(2304, 9))
        z = (z-z.mean(1,keepdims=True))/z.std(1,keepdims=True)
        job = "food", 0, dict(z=z, ids=np.arange(1024))
        with patch.object(ex.sources,"test_targets",side_effect=AssertionError):
            batch = ex._work(job)
        self.assertEqual(len(batch), 6)
        data, info = batch["food_main"]
        runs = [(data, dict(info, rep=i)) for i in range(5)]
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            ex._save(folder, "s", runs)
            ex._compare(folder, "s", runs)
            with self.assertRaises(FileExistsError):
                ex._save(folder, "s", runs)
            report = json.loads((folder/"s.json").read_bytes())
            self.assertEqual(report["runs"][0]["source"], "food")
            data["pred/switch"][0,0] += 1
            with self.assertRaises(ValueError):
                ex._compare(folder, "s", runs)
