"""Synthetic loader checks and an optional offline audit. No download or model fitting."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from placement_study import mhealth as m


eq = np.testing.assert_array_equal


def _fixture(labels):
    a = np.arange(len(labels))[:, None] * 100. + np.arange(1, 25)[None, :]
    a[:, -1] = labels
    log = BytesIO()
    np.savetxt(log, a, delimiter="\t", fmt="%.9g")
    log.seek(0)
    return log


class TestMHealth(unittest.TestCase):
    def test_runs_without_gaps_or_crossing(self):
        labels = np.repeat([0, 1, 2, 0, 2, 4], [3, 250, 100, 1, 99, 201])
        eq(m._starts(labels), [3, 103, 253, 453, 553])
        eq(m._starts([1]*99 + [0] + [1]*99), [])
        eq(m._starts([12]*100), [0])
        eq(m._starts([0]*250), [])
        eq(m._starts([12]*201 + [1]*100), [0, 100, 201])

    def test_log_order_indices_units_and_alignment(self):
        labels = np.r_[np.zeros(13), np.ones(101), np.full(106, 12)]
        data, n = m._read_subject(_fixture(labels), 10)
        self.assertEqual(n, len(labels))
        self.assertEqual(set(data), {"signals", "y", "subjects", "time"})
        self.assertEqual(data["signals"].shape, (3, 2, 100, 3))
        self.assertEqual(data["signals"].dtype, np.float64)
        eq(data["y"], [0, 11])
        eq(data["time"], [13, 114])
        eq(data["subjects"], [10, 10])
        for key in ("y", "subjects", "time"):
            self.assertEqual(data[key].dtype, np.int64)
        for sensor, column in enumerate((1, 6, 15)):
            for i, start in enumerate((13, 114)):
                expected = (np.arange(start, start+100)[:, None]*100.
                            + np.arange(column, column+3)[None, :])
                eq(data["signals"][sensor, i], expected)

    def test_tiling_matches_reference_scan(self):
        rng = np.random.default_rng(4113)
        rows = np.repeat(rng.integers(0, 13, 100), rng.integers(1, 322, 100))
        expected = []
        i = 0
        while i + 100 <= len(rows):
            if rows[i] and np.all(rows[i:i+100] == rows[i]):
                expected.append(i)
                i += 100
            else:
                i += 1
        eq(m._starts(rows), expected)

    def test_empty_short_and_bad_rows(self):
        data, n = m._read_subject(_fixture([4]*99), 1)
        self.assertEqual(n, 99)
        self.assertEqual(data["signals"].shape, (3, 0, 100, 3))
        for labels in ([], [0, -1], [1, 13], [1.01, 2], [np.nan], [[1], [2]]):
            with self.assertRaises(ValueError):
                m._starts(labels)
        with self.assertRaises(ValueError):
            m._read_subject(_fixture([1]*100), 0)
        with self.assertRaises(ValueError):
            m._read_subject(BytesIO(b"1\t2\t3\n"), 1)
        with self.assertRaises(ValueError):
            m._read_subject(BytesIO(b"nan\t"+b"1\t"*22+b"1\n"), 1)

    def test_archive_sha_and_truncation(self):
        payload = b"synthetic zip"
        with TemporaryDirectory() as temp, patch.multiple(
            m, ARCHIVE=Path(temp) / "raw.zip", ARCHIVE_BYTES=len(payload),
            ARCHIVE_SHA256=m.sha256(payload).hexdigest(),
        ), patch.object(m, "urlopen", return_value=BytesIO(payload)) as fetch:
            self.assertEqual(m._archive().read_bytes(), payload)
            self.assertEqual(m._archive().read_bytes(), payload)
            for bad in (payload[:-1], payload[:-1] + b"0"):
                m.ARCHIVE.write_bytes(bad)
                with self.assertRaises(ValueError):
                    m._archive()
            fetch.assert_called_once()

    def test_checked_cache_and_rebuild(self):
        data, rows = m._read_subject(_fixture(np.repeat(np.arange(1, 13), 100)), 1)
        with TemporaryDirectory() as temp, patch.multiple(
            m, ROOT=Path(temp), CACHE=Path(temp) / "windows.npz", SUBJECTS=(1,),
            WINDOWS=(12,), RAW_ROWS=(rows,), DATA_SHA256=m._digest(data),
        ), patch.object(m, "_archive", return_value=None), patch.object(
            m, "_build", return_value=data,
        ) as build:
            m.load()
            cached = m.load()
            build.assert_called_once()
            for k in m.FIELDS:
                eq(data[k], cached[k])
            cached["time"][1] -= 1
            with self.assertRaisesRegex(ValueError, "overlapping"):
                m._validate(cached)
            cached["time"][1] += 1
            cached["signals"][0, 0, 0, 1] = -1
            np.savez(m.CACHE, **cached)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                m.load()
            m.load(rebuild=True)
            eq(m.load()["signals"], data["signals"])

    @unittest.skipUnless(m.ARCHIVE.is_file() and m.CACHE.is_file(),
                         "Requires the local MHEALTH archive and prepared NPZ")
    def test_local_rows_against_independent_scan(self):
        """Check each sensor and its metadata directly against the original text."""
        m._verify_archive(m.ARCHIVE)
        with np.load(m.CACHE, allow_pickle=False) as cache:
            batch = {key: cache[key] for key in cache.files}
        m._validate(batch)
        cursor = 0
        total = 0
        with ZipFile(m.ARCHIVE) as archive:
            for subject in range(1, 11):
                last, pending = None, []
                with archive.open(f"MHEALTHDATASET/mHealth_subject{subject}.log") as stream:
                    for i, line in enumerate(stream):
                        total += 1
                        fields = line.split()
                        self.assertEqual(len(fields), 24)
                        action = int(fields[-1])
                        if action != last:
                            pending.clear()
                        last = action
                        if action == 0:
                            continue
                        pending.append([fields[:3], fields[5:8], fields[14:17]])
                        if len(pending) == 100:
                            self.assertEqual(batch["subjects"][cursor], subject)
                            self.assertEqual(batch["time"][cursor], i - 99)
                            self.assertEqual(batch["y"][cursor], action - 1)
                            eq(batch["signals"][:, cursor],
                               np.array(pending, dtype=np.float64).transpose(1, 0, 2))
                            cursor += 1
                            pending.clear()
        self.assertEqual((total, cursor), (1_215_745, 3355))
