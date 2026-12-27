"""Synthetic-only tests for payload-first acquisition. No GPU or held-out labels."""
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from io import StringIO
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

from tests.test_drift_meter import _FakeMeter, _source
from tests.test_drift_retest_meter import _synthetic_transfer
from utility_study import meter as r


class UtilityMeterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = Path(tmp.name)
        cls.folder, cls.cache = root/"records", root/"features"
        cls.folder.mkdir()
        cls.cache.mkdir()
        dims = {"letters": 5, "food": 6}
        for obj, attr, value in ((r.audit, "REFERENCE", root), (r.check_meter, "SOURCES", dims)):
            mock = patch.object(obj, attr, value)
            mock.start()
            cls.addClassCleanup(mock.stop)
        with threadpool_limits(limits=1):
            for source, d in dims.items():
                _source(root, cls.cache, source, d)
            hashes = {"paired_study/results/"+f.name: r.digest(f) for f in root.glob("*.*")}
            r.first._write(root/"release.json", {"sha256": hashes})
            cls.refs = {s: r._reference(s, cls.cache) for s in r.SOURCES}
        cls.device = _FakeMeter(3*1024**2, 256)
        clock = datetime(2026, 12, 1, tzinfo=timezone.utc)
        times = iter((clock + timedelta(seconds=60*j)).isoformat() for j in range(20))
        runtime = SimpleNamespace(CudaMeter=lambda *_: cls.device, now=lambda: next(times),
                                  device=lambda: {"name": "Synthetic RTX 4080 SUPER"})
        with redirect_stdout(StringIO()):
            r._collect(cls.folder, cls.refs, runtime, _synthetic_transfer, count(0, 10**9).__next__)

    def test_schedule_and_disjoint_probes(self):
        starts = set()
        self.assertEqual(r.SEEDS, (1030003, 1030021, 1030033, 1030051, 1030067))
        for source, i in r.ORDER:
            states, probes, order, levels = r._design(source, i)
            seed = [r.SEEDS[i], r.SOURCES.index(source)]
            expected = np.random.default_rng(seed+[0]).permutation([0]*8+[1]*8)
            np.testing.assert_array_equal(states, expected)
            self.assertEqual(states.dtype, np.uint8)
            starts.add(int(states[0]))
            prior = np.union1d(r.first.probe_rows(source, i), r.second.probe_rows(source, i))
            self.assertEqual(len(prior), 256)
            expected = np.random.default_rng(seed+[1]).permutation(np.setdiff1d(np.arange(1024), prior))
            np.testing.assert_array_equal(probes.ravel(), expected[:128])
            self.assertEqual(probes.shape, (16, 8))
            self.assertEqual(len(np.unique(probes)), 128)
            self.assertTrue(probes.min() >= 0 and probes.max() < 1024)
            self.assertEqual(np.intersect1d(prior, probes).size, 0)
            for k in order:
                np.testing.assert_array_equal(levels[k], r.timing.standards(4096, seed+[3+k]))
        self.assertEqual(starts, {0, 1})

    def test_new_id_groups_and_frozen_head(self):
        for s, n, start in (("letters", 18800, 15000), ("food", 25248, 19300)):
            pos = r.positions(s)
            for prior in (r.first, r.second):
                self.assertEqual(np.intersect1d(pos, prior.positions(s)).size, 0)
            for i, seed in enumerate(r.SEEDS):
                order = np.random.default_rng([seed, r.SOURCES.index(s), 2]).permutation(512)
                np.testing.assert_array_equal(pos[i], start+512*i+order)
            ids = np.random.default_rng(625007).permutation(n)[pos]
            self.assertEqual(len(np.unique(ids)), 2560)
            np.testing.assert_array_equal(self.refs[s]["ids"], ids)
            np.testing.assert_array_equal(self.refs[s]["z"][:, 1280:].astype("f2").argmax(2),
                                          self.refs[s]["clean"])
            self.assertEqual(np.intersect1d(pos, np.arange(14500, 18340)).size,
                             2560 if s == "letters" else 0)
            with patch.dict(r.ID_HASH, {s: "0"*64}), self.assertRaisesRegex(ValueError, "Held-out"):
                r._reference(s)

    def test_every_requested_copy_in_chronological_order(self):
        batches = iter(self.device.log)
        def expect(z, state):
            lengths = np.rint((z.ravel()+11)*[131072, 16384][state])
            for i in range(0, len(lengths), 256):
                np.testing.assert_array_equal(next(batches), lengths[i:i+256])
        for s, i in r.ORDER:
            with np.load(self.folder/f"{s}_h2d_{i}.npz", allow_pickle=False) as raw:
                z, states = raw["z"], raw["states"]
                self.assertNotIn("labels", raw)
                order = (0, 1) if (s == "letters") == (i%2 == 0) else (1, 0)
                levels = [r.timing.standards(4096, [r.SEEDS[i], r.SOURCES.index(s), 3+k]) for k in range(2)]
                for k in order:
                    expect(levels[k][:1024], k)
                    expect(levels[k], k)
                expect(z[:1280], 0)
                for j, k in enumerate(states):
                    expect(z[1280+32*j:1312+32*j], k)
                    expect(z[raw["probe_rows"][j]], k)
                for k in reversed(order):
                    expect(levels[k], k)
        self.assertIsNone(next(batches, None))
        self.assertEqual(self.device.checks, 20)

    def test_full_archive_without_hardware(self):
        result = r.verify(self.folder, self.cache)
        self.assertEqual(result["records"], 10)
        self.assertEqual(result["test_rows"], 5120)
        self.assertEqual(result["cost"]["probes"]["frames"], 1280)
        self.assertEqual(result["cost"]["payload"]["frames"], 5120)
        self.assertEqual(result["cost"]["all_h2d"]["bytes"],
                         sum(int(a.sum()) for a in self.device.log) + 40*r.BUFFER)
        for s in r.SOURCES:
            rows = list(r.runs(s, self.folder))
            self.assertEqual(len(rows), 5)
            for i, row in enumerate(rows):
                self.assertEqual(row["rep"], i)
                self.assertEqual(set(row), {"rep","z","x","probe_z","probe_x","states","ids","metadata"})
                self.assertEqual(row["z"].shape, (1792, r.check_meter.SOURCES[s]))
                np.testing.assert_array_equal(row["probe_z"], row["z"][r.probe_rows(s, i)])
                np.testing.assert_allclose(row["x"], row["z"], atol=4e-5)
                np.testing.assert_allclose(row["probe_x"], row["probe_z"], atol=4e-5)
                meta = row["metadata"]
                self.assertEqual(meta["window_order"], ["payload", "probes"])
                self.assertEqual(meta["recorded_probes"], 8)
                np.testing.assert_array_equal(meta["window_times_ns"],
                                              np.arange(1, 49).reshape(16, 3)*10**9)

    def test_reject_wrong_order_even_with_updated_digest(self):
        path = self.folder/"letters_h2d_0.json"
        manifest = self.folder/"manifest.json"
        originals = path.read_bytes(), manifest.read_bytes()
        try:
            meta = r.check_meter._read(path)
            meta["window_order"].reverse()
            path.write_text(r.json.dumps(meta), encoding="utf-8")
            hashes = r.check_meter._read(manifest)
            hashes[path.name] = r.digest(path)
            manifest.write_text(r.json.dumps(hashes), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "window_order"):
                r._index(self.folder)
        finally:
            path.write_bytes(originals[0])
            manifest.write_bytes(originals[1])

    def test_reject_invalid_timeline_and_inputs(self):
        s, i = r.ORDER[0]
        index = r._index(self.folder)
        ref = dict(self.refs[s], ids=r.first._reference(s)["ids"])
        with self.assertRaisesRegex(ValueError, "ids"):
            r._read(self.folder, s, i, ref, index)
        times = index[s, i][0]["window_times_ns"]
        times[0][1] = times[0][0]+1
        with self.assertRaisesRegex(ValueError, "payload batches"):
            r._read(self.folder, s, i, self.refs[s], index)
        times[0][1] = times[0][2]
        with self.assertRaisesRegex(ValueError, "chronology"):
            r._read(self.folder, s, i, self.refs[s], index)
        index = r._index(self.folder)
        index[s, i][0]["received_sha256"] = "0"*64
        with self.assertRaisesRegex(ValueError, "received"):
            r._read(self.folder, s, i, self.refs[s], index)
