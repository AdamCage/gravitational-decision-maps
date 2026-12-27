"""Synthetic vector checks. Never open released decisions or fit real models."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from adaptive_study import vector_check as vc


class VectorTests(unittest.TestCase):
    def test_strict_peak_threshold_and_row_counts(self):
        z = np.zeros((64, 3))
        u = z.copy()
        u[0] = [.25, -.25, .26]
        u[32] = [-1., .5, 0.]
        a = vc._totals(z, u)
        np.testing.assert_array_equal(a[:, 2:], [[1, 0], [2, 1]])
        np.testing.assert_allclose(a[:, :2], [[.76, .1926], [1.5, 1.25]])
        vc._check_totals(a, 3, vc.experiment._loss(z, u))
        a[0, 3] = 1
        with self.assertRaises(ValueError):
            vc._summary(np.stack([a, a], axis=1)[None], 3)

    def test_paired_series_bootstrap_and_pooled_rmse(self):
        e = np.array([[1., 3., 8., 4.], [2., 2., 0., 4.]])
        a = np.empty((2, 4, 2, 4))
        z = np.zeros((128, 3))
        for i, series in enumerate(e):
            err = np.repeat(series, 32)[:, None] + z
            a[i] = np.stack([vc._totals(z, err), vc._totals(z, 2 * err)], axis=1)
        r = vc._summary(a, 3)
        self.assertAlmostEqual(r["adaptive"]["rmse"], np.sqrt((e**2).mean()))
        self.assertAlmostEqual(r["context_boost"]["mae"], 2 * e.mean())
        self.assertEqual(r["adaptive"]["multiple_rate"], 7/8)
        rng = np.random.default_rng(622111)
        draws = np.hstack([rng.choice(series, (10000, 4)) for series in e])
        for key, delta in (("mae", -draws.mean(1)), ("rmse", -np.sqrt((draws**2).mean(1)))):
            np.testing.assert_allclose(r["contrasts"][key]["ci95"],
                                       np.percentile(delta, [2.5, 97.5]))
        a[:, :, 1] = a[:, :, 0]
        same = vc._summary(a, 3)
        self.assertEqual(same["contrasts"]["rmse"]["ci95"], [0., 0.])

    def test_synthetic_worker_rechecks_hash_and_top1(self):
        seed, d, n = 51, 4, 64
        z = np.random.default_rng(seed).normal(size=(1280+n, d))
        row = dict(rep=0, seed=seed, z=z, x=z.copy(), ids=np.arange(n))
        class Fake:
            def restore(self, x):
                return x, np.zeros(len(x), bool)
        models = {k: (Fake(), {}, z[1024:1280].argmax(1)) for k in vc.METHODS}
        run = dict(seed=seed, rep=0, adaptive={}, methods=dict(context_boost={}),
                   errors=dict(adaptive=vc.experiment._loss(z[1280:], z[1280:])))
        for k in ("calibration", "teacher", "received", "test_source", "restored"):
            run[k + "_sha256"] = vc.feature_digest(z[:1280] if k in ("calibration","teacher")
                                                   else z[1280:])
        a = dict(ids=row["ids"], blocks=np.arange(n)//32, abstain=np.zeros(n, bool))
        for k in (*vc.METHODS, "teacher", "identity"):
            a["val/" + k] = z[1024:1280].argmax(1)
        for k in (*vc.METHODS, "raw"):
            a["test/" + k] = z[1280:].argmax(1)
        with tempfile.TemporaryDirectory() as tmp, patch.object(vc, "_fit_pair", return_value=models):
            path = Path(tmp) / "mock.json"
            def replay():
                path.write_text(json.dumps(dict(runs=[run])), encoding="utf-8")
                np.savez(path.with_suffix(".npz"), **{k: v[None] for k, v in a.items()})
                return vc._one(("fresh", "mock", row), Path(tmp))
            self.assertFalse(replay()[1]["mock"].any())
            a["test/context_boost"][0] += 1
            with self.assertRaisesRegex(ValueError, "context_boost"):
                replay()
            a["test/context_boost"][0] -= 1
            run["restored_sha256"] = "invalid"
            with self.assertRaisesRegex(ValueError, "restored"):
                replay()

    def test_offline_roundtrip_and_modification(self):
        a = np.zeros((5, 32, 2, 4))
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(vc, "PANELS", {"mock": ("letters", "multiple")}), \
                patch.object(vc, "_bound", return_value="fixture"), \
                patch.object(vc, "_compute", return_value={"mock": a}) as fit:
            root = Path(tmp)
            run = dict(errors=dict(adaptive=dict(mae=0., mse=0., large=0, multiple=0)))
            (root/"mock.json").write_text(json.dumps(dict(runs=[run]*5)), encoding="utf-8")
            r = vc.run("write", root, root)
            self.assertEqual(r, vc.verify(root, root))
            fit.assert_called_once()
            self.assertEqual(r, vc.run("replay", root, root))
            with self.assertRaises(FileExistsError):
                vc.run("write", root, root)
            with (root/"vectors.npz").open("ab") as f:
                f.write(b"altered")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                vc.verify(root, root)


if __name__ == "__main__":
    unittest.main()
