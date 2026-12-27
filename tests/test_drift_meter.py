"""Synthetic-only tests. No CUDA runtime, external labels or feature downloads."""
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from threadpoolctl import threadpool_limits

from drift_study import meter as m


class _FakeMeter:
    version = 13000

    def __init__(self, limit, capacity):
        assert (limit, capacity) == (3*1024**2, 256)
        self.log = []
        self.checks = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def loop_check(self):
        self.checks += 1

    def measure(self, sizes, reverse):
        assert reverse is False and 0 < len(sizes) <= 256
        self.log.append(sizes.copy())
        # The same transfer time law leads to distinct 4 and 0.5 us per unit slopes.
        ms = ((5 + 4*sizes.astype(float)/131072.)/1000).astype("f4")
        return ms.astype("f8")*1000, 20_000_000


def _source(folder, cache, source, d):
    rng = np.random.default_rng(515+d)
    n = 6600
    count = {"letters": 18800, "food": 25248}[source]
    path = cache / f"{source}.npz"
    np.savez(path, x_train=rng.normal(size=(n, 6)), x_test=rng.normal(size=(count, 6)),
             y_train=np.arange(n)%d, sha_train=np.arange(n), sha_test=n+np.arange(count))
    with np.load(path, allow_pickle=False) as data:
        blocks, train, query = m.inputs(data)
    m._write(folder / f"{source}.json", dict(input_sha256=m.digest(path), training_rows=n, queries=count))
    np.savez(folder / f"{source}.npz", blocks=blocks,
             **{"clean/identity": np.tile(query.astype("f2").argmax(1), (5, 1)),
                "validation/teacher": np.stack(train)[:, 1024:].argmax(2)})


class DriftMeterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.folder = Path(tmp.name)
        cls.records = cls.folder/"records"
        cls.cache = cls.folder/"features"
        cls.cache.mkdir()
        dims = {"letters": 5, "food": 6}
        start = datetime(2026, 12, 1, tzinfo=timezone.utc)
        timestamps = [(start+timedelta(seconds=30*i)).isoformat() for i in range(20)]
        for obj, attr, value in ((m.audit, "REFERENCE", cls.folder), (m.check_meter, "SOURCES", dims)):
            mock = patch.object(obj, attr, value)
            mock.start()
            cls.addClassCleanup(mock.stop)
        cls.meter = _FakeMeter(3*1024**2, 256)
        with (threadpool_limits(limits=1), redirect_stdout(StringIO()),
              patch.object(m.timing, "CudaMeter", return_value=cls.meter),
              patch.object(m.timing, "device", return_value={"name": "Synthetic RTX 4080 SUPER"}),
              patch.object(m.timing, "now", side_effect=timestamps),
              patch.object(m.time, "sleep")):
            for name, d in dims.items():
                _source(cls.folder, cls.cache, name, d)
            hashes = {"paired_study/results/"+f.name: m.digest(f) for f in cls.folder.glob("*.*")}
            m._write(cls.folder/"release.json", {"sha256": hashes})
            cls.summary = m.record(cls.records, cls.cache)

    def test_positions_exclude_all_previous_measured_queries(self):
        for source, count in (("letters", 18800), ("food", 25248)):
            previous = np.zeros(count, bool)
            previous[:5120] = previous[14500:18340] = True
            if source == "letters":
                previous[5120:10720] = previous[13120:14144] = True
            pos = np.flatnonzero(~previous)[:2560]
            np.testing.assert_array_equal(m.positions(source).ravel(), pos)
            ids = np.random.default_rng(625007).permutation(count)[pos]
            rows = list(m.runs(source, self.records))
            np.testing.assert_array_equal(np.concatenate([r["ids"] for r in rows]), ids)
            self.assertEqual(len(rows), 5)
            for i, row in enumerate(rows):
                self.assertEqual(set(row), {"ids","rep","metadata","z","x","probe_z","probe_x","states"})
                self.assertEqual(row["rep"], i)
                self.assertEqual(row["x"].shape, (1792, m.check_meter.SOURCES[source]))
                p = m.probe_rows(source, i)
                self.assertEqual(len(np.unique(p)), 128)
                self.assertTrue(p.min() >= 0 and p.max() < 1024)
                self.assertEqual(p.shape, (16, 8))
                np.testing.assert_array_equal(row["probe_z"], row["z"][p])
                np.testing.assert_array_equal(row["states"], m.streams.meter_states(source, i))
                np.testing.assert_allclose(row["x"], row["z"], atol=4e-5)
                np.testing.assert_allclose(row["probe_x"], row["probe_z"], atol=4e-5)
                scales = row["metadata"]["scales"]
                np.testing.assert_allclose([d["slope"] for d in scales], [4., .5], atol=2e-6)

    def test_every_requested_copy_in_chronological_order(self):
        batches = iter(self.meter.log)
        def expect(z, state):
            lengths = np.rint((z.ravel()+11)*[131072, 16384][state])
            for i in range(0, len(lengths), 256):
                np.testing.assert_array_equal(next(batches), lengths[i:i+256])
        for s, i in m.ORDER:
            with np.load(self.records/f"{s}_h2d_{i}.npz", allow_pickle=False) as raw:
                z, states = raw["z"], raw["states"]
                self.assertNotIn("labels", raw)
                order = (0, 1) if (s == "letters") == (i%2 == 0) else (1, 0)
                levels = [m.timing.standards(4096, m.SEEDS[i]+43+k) for k in range(2)]
                for k in order:
                    expect(levels[k][:1024], k)
                    expect(levels[k], k)
                expect(z[:1280], 0)
                for j, k in enumerate(states):
                    expect(z[raw["probe_rows"][j]], k)
                    expect(z[1280+32*j:1312+32*j], k)
                for k in reversed(order):
                    expect(levels[k], k)
        self.assertIsNone(next(batches, None))
        self.assertEqual(self.meter.checks, 20)

    def test_total_cost_and_offline_verification(self):
        result = m.verify(self.records, self.cache)
        self.assertEqual(result["records"], 10)
        self.assertEqual(result["test_rows"], 5120)
        self.assertTrue(result["feature_cache_checked"])
        self.assertEqual(self.summary["manifest_sha256"], result["manifest_sha256"])
        cost = result["cost"]
        self.assertEqual(cost["total"]["frames"], 19200)
        for key, n in (("calibration", 1280), ("probes", 128), ("payload", 512)):
            self.assertEqual(cost[key]["frames"], n*10)
            self.assertEqual(cost[key]["transfers"], n*5*(5+6))
        self.assertEqual(cost["all_h2d"]["transfers"], 40+sum(map(len, self.meter.log)))
        self.assertEqual(cost["total"]["bytes"], 80*3*1024**2+sum(int(a.sum()) for a in self.meter.log))
        a, b = self.folder/"one.zip", self.folder/"two.zip"
        self.assertEqual(m._pack(self.records, a), m._pack(self.records, b))
        with ZipFile(a) as archive:
            self.assertEqual(len(archive.namelist()), 21)
        with self.assertRaises(FileExistsError):
            m._pack(self.records, b)

    def test_postamble_is_diagnostic_and_probe_times_are_fresh(self):
        with np.load(self.records/"letters_h2d_0.npz", allow_pickle=False) as f:
            raw = dict(f)
        row, stats = m._decode(raw, "letters", 0)
        raw["post"] *= 2
        after, updated = m._decode(raw, "letters", 0)
        self.assertNotEqual(stats["scales"], updated["scales"])
        for key in ("x", "probe_x"):
            np.testing.assert_array_equal(row[key], after[key])
        raw["probes"][0, 0, 0] += 1
        perturbed, _ = m._decode(raw, "letters", 0)
        self.assertEqual(np.count_nonzero(row["probe_x"] != perturbed["probe_x"]), 1)
        np.testing.assert_array_equal(row["x"], perturbed["x"])
        raw["pre"][1] *= -1
        with self.assertRaises(ArithmeticError):
            m._decode(raw, "letters", 0)

    def test_tampering_and_file_reuse(self):
        with patch.object(m.timing, "CudaMeter", side_effect=AssertionError):
            with self.assertRaises(FileExistsError):
                m.record(self.records, self.cache)
        path = self.records/"letters_h2d_0.npz"
        saved = path.read_bytes()
        try:
            path.write_bytes(saved+b"x")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                m.verify(self.records)
        finally:
            path.write_bytes(saved)
        with np.load(path, allow_pickle=False) as f:
            raw = dict(f)
        for key in ("states", "probe_rows"):
            bad = raw[key].copy()
            bad.flat[0] ^= 1
            with self.assertRaises(ValueError):
                m._decode(dict(raw, **{key: bad}), "letters", 0)
        for key in ("pre", "payload", "probes", "calibration_wall_ns", "post_wall_ns"):
            bad = raw[key].copy()
            bad.flat[0] = 0 if "wall" in key else .12345678
            with self.assertRaises(ValueError):
                m._check_times(dict(raw, **{key: bad}), 20)
        with self.assertRaisesRegex(ValueError, "interval"):
            m._check_times(raw, 1e-5)
