"""Tiny synthetic windows, fake clock and estimators. No GPU or archived data."""
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from drift_study import latency as t


class _Fixed:
    def __init__(self, shift):
        self.shift = shift
        self.sizes = []

    def transform(self, x):
        self.sizes.append(len(x))
        return np.roll(x, self.shift, axis=1)

    def predict(self, x):
        return self.transform(x).argmax(1)


class _Switch:
    def __init__(self):
        self.full_, self.context_ = _Fixed(1), _Fixed(2)
        self.windows = []

    def reset(self):
        self.windows.append([])
        self.mode = 0

    def observe(self, x, z):
        assert len(x) == len(z) == 8
        self.mode = len(self.windows[-1]) % 3
        self.windows[-1].append(x[0, 0])
        return SimpleNamespace(mode=t.MODES[self.mode])

    def transform(self, x):
        return np.roll(x, (self.mode+1)%3, axis=1)

    def predict(self, x):
        return self.transform(x).argmax(1)


def _fixture():
    x = np.zeros((16, 8, 3))
    x[:, :, 0] = np.arange(1, 17)[:, None]
    panel = dict(probe_x=x, probe_z=np.roll(x, 2, axis=2), query=np.tile(x, (1, 4, 1)))
    row = np.arange(16) % 3
    data = {"pred/"+name: np.full((16, 32), value) for name, value in zip(t.MODES, (1, 2, 0))}
    for key in t.ex.POLICIES:
        route = np.ones(16, int) if key in ("mae", "teacher") else row
        data["mode/"+key] = route
        data["pred/"+key] = np.tile(((route+1)%3)[:, None], (1, 32))
    return panel, data


def _costs(model, panel, data):
    with patch.object(t, "perf_counter_ns", side_effect=count(0, 500)):
        return t._benchmark(model, panel, data, t._schedule(t.SEED))


class DriftLatencyTests(unittest.TestCase):
    def test_equal_coverage_time_pairing_and_probes(self):
        model = _Switch()
        panel, data = _fixture()
        costs = _costs(model, panel, data)
        self.assertEqual(model.windows, [list(range(1, 17))]*(t.WARMUP+t.PASSES))
        self.assertGreaterEqual(16*t.PASSES, 32)
        for predictor in (model.full_, model.context_):
            self.assertEqual(predictor.sizes.count(8), 2*(t.WARMUP+t.PASSES)*16)
            self.assertEqual(predictor.sizes.count(32), (t.WARMUP+t.PASSES)*16)
        t._statistics(costs)
        self.assertEqual(costs["observe_transform"]["samples_ns"], [1000]*(16*t.PASSES))
        self.assertEqual(costs["observe"]["median_ms"], .0005)
        costs["observe_transform"]["samples_ns"][0] += 1
        with self.assertRaisesRegex(ValueError, "pair"):
            t._statistics(costs)

    def test_teacher_ties_use_mae_then_declared_order(self):
        model = _Switch()
        x = np.tile([5., 4., 3.], (8, 1))
        z = np.roll(x, 2, axis=1)
        self.assertEqual(t._select(model, x, z, True), 1)
        self.assertEqual(t._select(model, x, z, False), 1)
        # Both corrections have four hits. MAE must break the tie for context.
        x = np.tile([1., 0., -1.], (8, 1))
        z = np.tile([0., -1., 1.], (8, 1))
        z[:4] = [0., .01, 0.]
        self.assertEqual(t._select(model, x, z, True), 1)
        x[:] = 0.
        self.assertEqual(t._select(model, x, z, True), 0)
        self.assertEqual(t._select(model, x, z, False), 0)

    def test_mode_and_prediction_drift(self):
        panel, data = _fixture()
        chosen = {k: v.copy() for k, v in data.items() if k.startswith("mode/")}
        with patch.object(t.ex, "choose", return_value=(chosen, 10)):
            t._parity(_Switch(), panel, data)
            data["pred/probe2"][0, 0] += 1
            with self.assertRaisesRegex(ValueError, "probe2"):
                t._parity(_Switch(), panel, data)
        data["mode/teacher"][0] = 0
        with self.assertRaisesRegex(ValueError, "teacher"):
            _costs(_Switch(), panel, data)
        data["mode/teacher"][0] = 1
        data["pred/switch"][1, 0] += 1
        with self.assertRaisesRegex(ValueError, "predictions"):
            _costs(_Switch(), panel, data)

    def test_offline_verifier_without_refit_or_clock(self):
        costs = _costs(_Switch(), *_fixture())
        with (TemporaryDirectory() as work, patch.object(t.lock, "LOCK", Path(work)/"lock.json"),
              patch.object(t, "_archive", return_value=({"seed": 77}, None, None)),
              patch.object(t, "_fit", side_effect=AssertionError),
              patch.object(t, "perf_counter_ns", side_effect=AssertionError)):
            t.lock.write_json(t.lock.LOCK, {})
            env = dict(logical_cpu=0, gc_enabled=True, processor="fake", os="stub", python="3",
                       numpy="2", sklearn="1", threadpools=[dict(internal_api="fake", num_threads=1)])
            panels = {tag: dict(seed=77, all_modes_match=True, all_top1_match=True, operations=costs,
                                schedule_seed=t.SEED+i, order=t._schedule(t.SEED+i))
                      for i, tag in enumerate(t.TAGS)}
            report = dict(t._design(), environment=env, conditions=panels)
            def verify(name):
                path = Path(work)/name
                t.lock.write_json(path, report)
                return t.verify(path)
            self.assertEqual(verify("ok.json")["conditions"], 5)
            costs["observe"]["p95_ms"] += 1
            with self.assertRaisesRegex(ValueError, "p95"):
                verify("bad.json")
            costs["observe"]["p95_ms"] = .0005
            panels[t.TAGS[0]]["order"][0][0].reverse()
            with self.assertRaisesRegex(ValueError, "order"):
                verify("wrong_order.json")
