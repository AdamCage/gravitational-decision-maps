"""Offline tests of REALDISP preparation. No estimator is imported."""
from hashlib import sha256
from importlib.util import find_spec
from io import BytesIO
from itertools import groupby
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from shared_history import realdisp as rd


eq = np.testing.assert_array_equal


def _session():
    rec = np.repeat(["subject2_ideal_1", "subject2_ideal_2", "subject2_mutual4_1",
                     "subject2_self_1", "subject2_self_2"], [63, 399, 112, 99, 100])
    clock = np.concatenate([np.arange(n) / 50 for n in (63, 399, 112, 99, 100)])
    names = np.array(["walk"] * len(rec), dtype=object)
    names[63:69] = None
    names[69:190] = "jump"
    names[290] = None
    xyz = np.arange(len(rec) * 9, dtype=np.float32).reshape(-1, 9)
    return rec, clock, names, xyz, ["walk", "jump"]


class TestRealdisp(unittest.TestCase):
    def test_tiling_and_label_boundaries(self):
        labels = np.repeat([0, 1, 2, 0, 2, 33], [3, 250, 100, 1, 99, 201])
        eq(rd._starts(labels), [3, 103, 253, 453, 553])
        eq(rd._starts([1] * 99 + [0] + [1] * 99), [])
        eq(rd._starts([0] * 100), [])
        eq(rd._starts([33] * 100), [0])
        for bad in ([34], [-1], [1.5], [np.nan], [[1], [2]]):
            with self.assertRaises(ValueError):
                rd._starts(bad)

    def test_clock_restart_log_offsets_and_device_alignment(self):
        fixture = _session()
        ideal, user = [rd._session(2, which, *fixture) for which in range(2)]
        eq(ideal["time"], [69, 190, 291])
        eq(ideal["y"], [1, 0, 0])
        eq(ideal["recording"], [2, 2, 2])
        eq(user["time"], [99])
        eq(user["recording"], [2])
        eq(user["session"], [1])
        self.assertIsNone(rd._session(3, 0, *fixture))
        pair = rd._concat([ideal, user])
        eq(pair["session"], [0, 0, 0, 1])
        eq(pair["subjects"], [2] * 4)
        self.assertEqual(pair["signals"].shape, (3, 4, 100, 3))
        self.assertEqual(pair["signals"].dtype, np.float64)
        for j, start in enumerate((69, 190, 291, 63 + 399 + 112 + 99)):
            for site in range(3):
                eq(pair["signals"][site, j], fixture[3][start:start+100, 3*site:3*site+3])

    def test_equal_activities_on_opposite_sides_of_reset_stay_separate(self):
        rec = np.repeat(["subject1_ideal_1", "subject1_ideal_2"], [99, 99])
        clock = np.tile(np.arange(99) / 50, 2)
        result = rd._session(1, 0, rec, clock, np.repeat("run", 198),
                             np.ones((198, 9)), ["run"])
        self.assertEqual(result["signals"].shape, (3, 0, 100, 3))

    def test_bad_clock_recording_label_or_signal(self):
        for k, row, value in ((0, 0, "subject2_ideal_3"), (1, 12, 0.),
                              (2, 33, "unknown"), (3, 201, np.nan)):
            fixture = _session()
            fixture[k][row] = value
            with self.assertRaises(ValueError):
                rd._session(2, 0, *fixture)

    def test_pinned_input_and_cache_integrity(self):
        with TemporaryDirectory() as work, patch.object(rd, "ROOT", Path(work)):
            data = b"test file"
            spec = len(data), sha256(data).hexdigest()
            with patch.object(rd, "urlopen", return_value=BytesIO(data)) as get:
                path = rd._file("continuous/sub-1.parquet", spec)
                self.assertEqual(rd._file("continuous/sub-1.parquet", spec).read_bytes(), data)
                for bad in (data[:-1], data[:-1] + b"0"):
                    path.write_bytes(bad)
                    with self.assertRaises(ValueError):
                        rd._file("continuous/sub-1.parquet", spec)
                get.assert_called_once()
            batch = rd._concat([rd._session(2, i, *_session()) for i in range(2)])
            with patch.multiple(rd, SUBJECTS=(2,), COUNTS=((3,), (1,)), CACHE=Path(work)/"data.npz",
                                DATA_SHA256=rd._digest(batch)), patch.object(
                                    rd, "_build", return_value=batch) as build:
                rd.load()
                loaded = rd.load()
                build.assert_called_once()
                for key in rd.FIELDS:
                    eq(loaded[key], batch[key])
                loaded["time"][1] = loaded["time"][0] + 99
                with self.assertRaisesRegex(ValueError, "Overlapping"):
                    rd._validate(loaded)
                loaded["time"] = batch["time"]
                loaded["signals"][0, 0, 0, 0] *= -1
                np.savez(rd.CACHE, **loaded)
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    rd.load()

    @unittest.skipUnless(rd.CACHE.is_file(), "Local REALDISP cache required")
    def test_local_sessions_and_identities(self):
        batch = rd.load()
        self.assertEqual(batch["signals"].shape, (3, 8745, 100, 3))
        eq(np.unique(batch["subjects"]), [1, 2, 3, 4, 5, 8, 9, 10, 11, 12])
        eq(np.bincount(batch["session"]), [4342, 4403])
        self.assertEqual(len(set(zip(batch["subjects"], batch["session"], batch["time"]))), 8745)

    @unittest.skipUnless(find_spec("pyarrow") and rd.CACHE.is_file() and
                         all((rd.ROOT / f"sub-{i}__body.parquet").is_file() for i in range(1, 18))
                         and (rd.ROOT / "manifest.json").is_file() and (rd.ROOT / "README.md").is_file(),
                         "Local continuous tables, NPZ, metadata and PyArrow required")
    def test_independent_scan_of_local_logs(self):
        import pyarrow.parquet as pq

        data = rd.load()
        rd._sources()  # All files exist. Recheck all 17 LFS hashes and metadata.
        activities = json.loads((rd.ROOT / "manifest.json").read_bytes())["activities"]
        columns = [f"{site}_acc_{axis}" for site in ("back", "right_lower_arm", "right_calf")
                   for axis in "xyz"]
        cursor = 0
        chosen = []
        for person in range(1, 13):
            path = rd.ROOT / f"sub-{person}__body.parquet"
            raw = pq.ParquetFile(path).read(columns=["recording", "activity", *columns])
            records = raw["recording"].to_numpy()
            actions = raw["activity"].to_numpy()
            signals = np.column_stack([raw[k].to_numpy() for k in columns])
            windows = [[], []]
            row, offset = 0, [0, 0]
            for (record, label), group in groupby(zip(records, actions, strict=True)):
                length = sum(1 for _ in group)
                _, setup, part = record.split("_")
                if setup in ("ideal", "self"):
                    mode = int(setup == "self")
                    if label is not None:
                        for k in range(length // 100):
                            windows[mode].append((row + 100*k, offset[mode] + 100*k,
                                                  int(part), activities.index(label)))
                    offset[mode] += length
                row += length
            if min(map(len, windows)) < 129:
                continue
            chosen.append(person)
            for mode, session in enumerate(windows):
                for start, log_start, part, label in session:
                    eq([data[k][cursor] for k in ("subjects", "session", "time", "recording", "y")],
                       [person, mode, log_start, part, label])
                    xyz = signals[start:start+100].reshape(100, 3, 3).transpose(1, 0, 2)
                    eq(xyz, data["signals"][:, cursor])
                    cursor += 1
        self.assertEqual(chosen, [1, 2, 3, 4, 5, 8, 9, 10, 11, 12])
        self.assertEqual(cursor, 8745)
