"""Synthetic fixtures with a fake clock and estimators. No live benchmarks."""
from itertools import count
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from adaptive_study import latency as t


class _Predictor:
    def __init__(self, fail_on=0):
        self.fail_on = fail_on
        self.calls = []

    def predict(self, x):
        indices = x[:, 0].astype(int)
        self.calls.append(indices.tolist())
        y = indices % 3
        if len(x) == self.fail_on:
            y[0] = (y[0]+1) % 3
        return y


class LatencyTests(unittest.TestCase):
    def test_schedule_and_batch_only_disagreement(self):
        self.assertGreaterEqual(t.REPEATS, 31)
        self.assertEqual(t.BATCHES, (1, 32, 256))
        x = np.arange(300, dtype=float)[:, None]
        expected = {k: np.arange(300)%3 for k in t.NAMES}
        models = {k: _Predictor(32 if k == "adaptive" else 0) for k in t.NAMES}
        with patch.object(t, "perf_counter_ns", side_effect=count(0, 100000)), (
            patch.object(t, "REPEATS", 3)
        ), patch.object(t, "WARMUP", 2):
            result = t._benchmark(models, x, expected, np.random.default_rng(59))
        self.assertFalse(result["all_top1_match"])
        self.assertFalse(any(result["full_mismatch_indices"].values()))
        self.assertEqual(len(models["profile"].calls), 1+5*3)
        for k in t.NAMES:
            self.assertEqual(models[k].calls, models["profile"].calls)
        batch = result["batches"]["32"]
        self.assertEqual(len(batch["order"]), 5)
        for order in batch["order"]:
            self.assertEqual(set(order), set(t.NAMES))
        stats = batch["methods"]["adaptive"]
        self.assertEqual((stats["mismatches"], stats["warmup_mismatches"]), (3, 2))
        self.assertEqual(stats["samples_ns"], [100000]*3)
        self.assertEqual((stats["median_ms"], stats["p95_ms"]), (.1, .1))

    def test_fit_never_receives_queries(self):
        x = np.arange(t.CAL*3, dtype=float).reshape(-1, 3)
        z = -x
        with patch.object(t, "AdaptiveScoreRepair", side_effect=[Mock(), Mock()]) as new, (
            patch.object(t, "PairedScoreRepair")
        ), patch.object(t, "perf_counter_ns", side_effect=count()):
            models, times = t._fit(x, z, 42, t.NAMES)
            with self.assertRaises(ValueError):
                t._fit(np.vstack([x, x]), np.vstack([z, z]), 42, t.NAMES)
        self.assertEqual([c.kwargs["pursuit"] for c in new.call_args_list], [False, True])
        for name, model in models.items():
            call = model.fit.call_args
            self.assertEqual(times[name], 1)
            np.testing.assert_array_equal(call.args[0], x[:1024])
            np.testing.assert_array_equal(call.args[1], z[:1024])
            if name == "profile":
                self.assertFalse(call.kwargs)
            else:
                xv, zv = call.kwargs["validation"]
                np.testing.assert_array_equal(xv, x[1024:])
                np.testing.assert_array_equal(zv, z[1024:])

    def test_affinity_restored_on_error(self):
        fake = Mock()
        fake.cpu_affinity.side_effect = [[2, 3], None, [3], None]
        with patch.object(t.psutil, "Process", return_value=fake), patch.object(t, "threadpool_limits"), (
            patch.object(t, "threadpool_info", return_value=[])
        ), patch.object(t.platform, "processor", return_value="fixture"):
            with self.assertRaisesRegex(RuntimeError, "interrupt"):
                with t._single_cpu(3) as env:
                    self.assertEqual(env["logical_cpu"], 3)
                    raise RuntimeError("interrupt")
        fake.cpu_affinity.assert_called_with([2, 3])

    def test_labels_excluded_and_digest_checked(self):
        z = np.arange((t.CAL+256)*3, dtype=float).reshape(-1, 3)
        x = -z
        tag = "fresh_food"
        row = dict(x=x, z=z, ids=np.arange(256), blocks=np.arange(256)//32, metadata={})
        run = dict(seed=t.fresh.SEEDS[0], rep=0, record={}, teacher_sha256=t.feature_digest(z[:t.CAL]),
                   calibration_sha256=t.feature_digest(x[:t.CAL]), received_sha256=t.feature_digest(x[t.CAL:]),
                   test_source_sha256=t.feature_digest(z[t.CAL:]))
        report = dict(tag=tag, source="food", kind="fresh", condition="h2d", runs=[run],
                      decisions_sha256="fixture")
        with TemporaryDirectory() as folder, patch.object(t.audit, "verify"), (
            patch.object(t.fresh, "runs", side_effect=lambda *a, **k: iter([row]))
        ) as loader:
            folder = Path(folder)
            (folder/(tag+".json")).write_text(json.dumps(report), encoding="utf-8")
            decisions = {"test/"+k: np.zeros((1, 256), dtype=np.uint8) for k in t.NAMES}
            np.savez(folder/(tag+".npz"), ids=row["ids"][None], blocks=row["blocks"][None], **decisions)
            a, b, q, _, _ = t._inputs(tag, folder, folder)
            loader.assert_called_once_with("food", folder, labels=False)
            np.testing.assert_array_equal(a, x[:t.CAL])
            np.testing.assert_array_equal(b, z[:t.CAL])
            np.testing.assert_array_equal(q, x[t.CAL:])
            x[-1, -1] += 1
            with self.assertRaisesRegex(ValueError, "received"):
                t._inputs(tag, folder, folder)

    def test_simulation_uses_archived_scores_and_registered_seed(self):
        tag = "external_multiple"
        z = np.zeros((t.CAL+256, 3))
        x = z+1
        query = x[t.CAL:]
        run = dict(seed=t.channels.SEEDS[0], rep=0, teacher_sha256=t.feature_digest(z[:t.CAL]),
                   calibration_sha256=t.feature_digest(x[:t.CAL]), received_sha256=t.feature_digest(query),
                   test_source_sha256=t.feature_digest(z[t.CAL:]))
        report = dict(tag=tag, source="external", kind="sim", condition="multiple", runs=[run],
                      decisions_sha256="fixture")
        with TemporaryDirectory() as folder, patch.object(t.audit, "verify"), (
            patch.object(t.channels, "simulate", return_value=(x[:t.CAL], {"multiple": query}, {}))
        ) as simulate, patch.object(t.fresh, "runs", side_effect=AssertionError):
            folder = Path(folder)
            (folder/(tag+".json")).write_text(json.dumps(report), encoding="utf-8")
            decisions = {"test/"+k: np.zeros((1, 256), dtype=np.uint8) for k in t.NAMES}
            np.savez(folder/(tag+".npz"), **{"source/z": z[None], **decisions})
            _, _, q, _, _ = t._inputs(tag, folder, None)
            np.testing.assert_array_equal(q, query)
            np.testing.assert_array_equal(simulate.call_args.args[0], z)
            self.assertEqual(simulate.call_args.args[1:], ("external", 0))
            run["seed"] += 1
            (folder/(tag+".json")).write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "repeat"):
                t._inputs(tag, folder, None)
