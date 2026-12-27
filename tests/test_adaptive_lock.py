import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from adaptive_study import lock


class LockTests(unittest.TestCase):
    def test_require_every_panel(self):
        names = lock.roster()
        self.assertEqual(len(names),41)
        self.assertEqual(names["external_multiple"],("sim","external","multiple"))
        self.assertEqual(names["fresh_food"],("fresh","food","h2d"))
        with tempfile.TemporaryDirectory() as work, self.assertRaises(ValueError):
            lock.validate(Path(work))

    def test_binding_and_text_translation(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            path = folder/"info.json"
            path.write_bytes(b'{}\r\n')
            old = lock.text_digest(path)
            path.write_bytes(b'{}\n')
            self.assertEqual(old,lock.text_digest(path))
            target = folder/"lock.json"
            with patch.object(lock,"validate",return_value={"one":{"json":old}}):
                lock.bind(folder,path,target)
                lock.verify(folder,target)
                with self.assertRaises(FileExistsError):
                    lock.bind(folder,path,target)
            with patch.object(lock,"validate",return_value={"one":{"json":"wrong"}}):
                with self.assertRaises(ValueError):
                    lock.verify(folder,target)

    def test_fresh_ids_and_order(self):
        meta = dict(source="food",runs=[])
        for rep,seed in enumerate(lock.fresh.SEEDS):
            meta["runs"].append(dict(rep=rep,seed=seed,record=dict(source="food",rep=rep,
                                                                  seed=seed,round_trip=True)))
        ids = np.random.default_rng(625007).permutation(25248)[14500:18340].reshape(5,768)
        blocks = np.tile(np.arange(768)//32,(5,1))
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            np.savez(folder/"fresh_food.npz",ids=ids,blocks=blocks)
            lock._verify_fresh(folder,"fresh_food",meta)
            np.savez(folder/"fresh_food.npz",ids=ids[::-1],blocks=blocks)
            with self.assertRaises(ValueError):
                lock._verify_fresh(folder,"fresh_food",meta)
