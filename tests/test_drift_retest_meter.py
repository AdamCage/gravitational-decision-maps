"""Synthetic retest acquisition. No GPU runtime, network or real inputs."""
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from drift_study import retest_meter as r
from tests.test_drift_meter import _FakeMeter


def _fixture(source):
    d = r.check_meter.SOURCES[source]
    ids = np.arange(2560).reshape(5, 512)
    cal_ids = np.arange(6400).reshape(5, 1280)
    which = np.hstack((cal_ids, ids)) % d
    z = np.eye(d)[which] * np.sqrt(d/2)
    z -= np.roll(z, 1, axis=2)
    return dict(ids=ids, cal_ids=cal_ids, z=z, clean=z[:, 1280:].astype("f2").argmax(2),
                teacher=z[:, 1024:1280].argmax(2), cache="synthetic")


def _synthetic_transfer(device, values, k, warmup=False):
    lengths = np.rint((11+values)*[131072, 16384][k]).astype(int).ravel()
    chunks = [device.measure(lengths[j:j+256], False) for j in range(0, len(lengths), 256)]
    durations, wall = zip(*chunks, strict=True)
    return np.concatenate(durations).reshape(values.shape), np.asarray(wall, dtype=np.int64)


class RetestMeterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.folder = Path(tmp.name)
        cls.device = _FakeMeter(3*1024**2, 256)
        clock = datetime(2026, 12, 1, tzinfo=timezone.utc)
        times = iter((clock + timedelta(seconds=60*j)).isoformat() for j in range(20))
        runtime = SimpleNamespace(CudaMeter=lambda *_: cls.device, now=lambda: next(times),
                                  device=lambda: {"name": "Synthetic RTX 4080 SUPER"})
        cls.refs = {s: r._reorder(s, _fixture(s)) for s in r.SOURCES}
        with redirect_stdout(StringIO()):
            r._collect(cls.folder, cls.refs, runtime, _synthetic_transfer)

    def test_schedule_and_disjoint_probes(self):
        starts = set()
        self.assertFalse(set(r.SEEDS) & set(r.first.SEEDS))
        for source, i in r.ORDER:
            states, probes, order, levels = r._design(source, i)
            seed = [r.SEEDS[i], r.SOURCES.index(source)]
            expected = np.random.default_rng(seed+[0]).permutation([0]*8+[1]*8)
            np.testing.assert_array_equal(states, expected)
            self.assertEqual(states.dtype, np.uint8)
            starts.add(int(states[0]))
            prior = r.first.probe_rows(source, i)
            self.assertEqual(probes.shape, (16, 8))
            self.assertEqual(len(np.unique(probes)), 128)
            self.assertTrue(probes.min() >= 0 and probes.max() < 1024)
            self.assertEqual(np.intersect1d(prior, probes).size, 0)
            for k in order:
                np.testing.assert_array_equal(levels[k], r.timing.standards(4096, seed+[3+k]))
        self.assertEqual(starts, {0, 1})

    def test_query_sets_preserved_per_repeat(self):
        for s in r.SOURCES:
            old, new = _fixture(s), self.refs[s]
            orig = r.first.positions(s)
            new_pos = r.positions(s)
            np.testing.assert_array_equal(orig, np.sort(new_pos, axis=1))
            for i, seed in enumerate(r.SEEDS):
                order = np.random.default_rng([seed, r.SOURCES.index(s), 2]).permutation(512)
                self.assertFalse(np.array_equal(new_pos[i], orig[i]))
                np.testing.assert_array_equal(new["ids"][i], old["ids"][i, order])
                np.testing.assert_array_equal(new["clean"][i], old["clean"][i, order])
                np.testing.assert_array_equal(new["z"][i, :1280], old["z"][i, :1280])
                np.testing.assert_array_equal(new["z"][i, 1280:], old["z"][i, 1280+order])

    def test_full_archive_without_hardware(self):
        index = r._index(self.folder)
        self.assertEqual(tuple(index), r.ORDER)
        self.assertEqual(self.device.checks, 20)
        costs = []
        for s, i in r.ORDER:
            row = r._read(self.folder, s, i, self.refs[s], index)
            self.assertEqual(set(row), {"rep","z","x","probe_z","probe_x","states","ids","metadata"})
            self.assertEqual(row["z"].shape, (1792, r.check_meter.SOURCES[s]))
            np.testing.assert_array_equal(row["probe_z"], row["z"][r.probe_rows(s, i)])
            np.testing.assert_allclose(row["x"], row["z"], atol=4e-5)
            np.testing.assert_allclose(row["probe_x"], row["probe_z"], atol=4e-5)
            costs.append(row["metadata"]["cost"]["all_h2d"]["bytes"])
        self.assertEqual(sum(costs), sum(int(a.sum()) for a in self.device.log) + 40*r.BUFFER)

    def test_reject_old_or_corrupted_inputs(self):
        s, i = r.ORDER[0]
        index = r._index(self.folder)
        with self.assertRaisesRegex(ValueError, "ids"):
            r._read(self.folder, s, i, _fixture(s), index)
        with np.load(self.folder/f"{s}_h2d_{i}.npz", allow_pickle=False) as f:
            raw = dict(f)
        for key in ("states", "probe_rows"):
            bad = raw[key].copy()
            bad.flat[0] ^= 1
            with self.assertRaises(ValueError):
                r._decode(dict(raw, **{key: bad}), i, r._design(s, i))
        index[s, i][0]["received_sha256"] = "0"*64
        with self.assertRaisesRegex(ValueError, "received"):
            r._read(self.folder, s, i, self.refs[s], index)
        with self.assertRaises(FileExistsError):
            r.record(self.folder)
