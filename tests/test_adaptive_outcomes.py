import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import tempfile

import numpy as np
from adaptive_study import outcomes, replay


class TestOutcomes(unittest.TestCase):
    def test_equal_weight_mse(self):
        def run(k):
            return dict(adaptive=dict(config=dict(coupled=1)),fit_seconds=dict(adaptive=2.),predict_seconds=.1,
                        errors=dict(adaptive=dict(mae=k,mse=k*k,multiple=2,large=8)))
        stats = outcomes._metrics([run(3.),run(4.)])
        self.assertAlmostEqual(stats["errors"]["adaptive"]["rmse"],np.sqrt(12.5))
        self.assertEqual(stats["errors"]["adaptive"]["multiple"],4)

    def test_no_targets_until_id_and_score_checks(self):
        z = np.zeros((5,2304,46))
        ids = np.arange(5120)
        data = SimpleNamespace(test_ids=ids,calibration=z[:,:1280],test=z[:,1280:].reshape(5120,46))
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            np.savez(folder/"external_multiple.npz",ids=ids,**{"source/z":z})
            with patch.object(outcomes.external,"inputs",return_value=data), \
                    patch.object(outcomes.external,"labels",side_effect=AssertionError):
                data.test_ids = ids[::-1]
                with self.assertRaisesRegex(ValueError,"order"):
                    outcomes.reveal(folder,folder)
                data.test_ids = ids
                data.test[0,0] = 2.
                with self.assertRaisesRegex(ValueError,"scores"):
                    outcomes.reveal(folder,folder)

    def test_replay_preserves_metadata(self):
        d = dict(predict_seconds=.32,fit_seconds=dict(model=1.),restored_sha256="hash",selected="hist")
        self.assertEqual(replay._stable(d),dict(restored_sha256="hash",selected="hist"))
