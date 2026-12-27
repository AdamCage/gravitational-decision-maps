"""Synthetic-only acquisition and verification. Never invoke CUDA or a device probe."""
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from threadpoolctl import threadpool_limits

from adaptive_study import fresh


class _FakeMeter:
    version = 13000

    def __init__(self, limit, capacity):
        assert (limit, capacity) == (3*1024**2, 256)
        self.checks = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if exc[0] is None:
            assert self.checks == 21

    def loop_check(self):
        self.checks += 1

    def measure(self, sizes, reverse):
        assert not reverse and 0 < len(sizes) <= 256
        ms = ((64+3*(sizes/131072.-11.))/1000).astype("f4")
        return ms.astype("f8")*1000, 20_000_000


def _source(folder, cache, source, d):
    rng = np.random.default_rng(515+d)
    n, m = 6600, 18500
    features = cache / f"{source}.npz"
    # No test labels in the feature cache. The acquisition must not request them.
    np.savez(features, x_train=rng.normal(size=(n, 6)), x_test=rng.normal(size=(m, 6)),
             y_train=np.arange(n)%d, sha_train=np.arange(n), sha_test=n+np.arange(m))
    with np.load(features, allow_pickle=False) as data:
        blocks, train, query = fresh.inputs(data)
    fresh._write(folder / f"{source}.json", dict(input_sha256=fresh.digest(features),
                                                training_rows=n, queries=m))
    np.savez(folder / f"{source}.npz", blocks=blocks, labels=(np.arange(m)%d).astype(np.uint8),
             **{"clean/identity": np.tile(query.astype("f2").argmax(1), (5, 1)),
                "validation/teacher": np.stack(train)[:, 1024:].argmax(2)})


class FreshTests(unittest.TestCase):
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
        timestamps = [(start+timedelta(seconds=10*i)).isoformat() for i in range(20)]
        for obj, attr, value in ((fresh.audit, "REFERENCE", cls.folder), (fresh.check_meter, "SOURCES", dims)):
            mock = patch.object(obj, attr, value)
            mock.start()
            cls.addClassCleanup(mock.stop)
        with threadpool_limits(limits=1), redirect_stdout(StringIO()), (
            patch.object(fresh.timing, "CudaMeter", _FakeMeter)
        ), patch.object(fresh.timing, "device", return_value={"name": "Synthetic RTX 4080 SUPER"}), (
            patch.object(fresh.timing, "now", side_effect=timestamps)
        ), patch.object(fresh.timing.time, "sleep"):
            for name, d in dims.items():
                _source(cls.folder, cls.cache, name, d)
            hashes = {"paired_study/results/"+f.name: fresh.digest(f) for f in cls.folder.glob("*.*")}
            fresh._write(cls.folder/"release.json", {"sha256": hashes})
            cls.result = fresh.record(cls.records, cls.cache)

    def test_schedule_and_offline_replay(self):
        self.assertEqual(self.result["test_rows"], 7680)
        self.assertFalse(set(fresh.SEEDS) & set(fresh.timing.SEEDS))
        self.assertEqual(len(set(fresh.SEEDS)), 5)
        self.assertEqual(fresh.ORDER[:4], (("letters", 0), ("food", 0), ("food", 1), ("letters", 1)))
        checked = fresh.verify(self.records, self.cache)
        self.assertTrue(checked["feature_cache_checked"])
        self.assertEqual(self.result["manifest_sha256"], checked["manifest_sha256"])
        ids = np.random.default_rng(625007).permutation(18500)[14500:18340].reshape(5, 768)
        for i, row in enumerate(fresh.runs("letters", self.records)):
            self.assertEqual(row["z"].shape, (2048, 5))
            np.testing.assert_array_equal(row["ids"], ids[i])
            np.testing.assert_array_equal(row["labels"], ids[i]%5)
            np.testing.assert_array_equal(row["blocks"], np.arange(768)//32)
            np.testing.assert_allclose(row["quant"], row["z"], atol=.5/131072)
            np.testing.assert_allclose(row["x"], row["z"], atol=8e-6)
        self.assertNotIn("labels", next(fresh.runs("food", self.records, labels=False)))
        with np.load(self.records/"letters_h2d_0.npz", allow_pickle=False) as data:
            self.assertNotIn("labels", data.files)
            self.assertEqual(data["pre"].shape, data["post"].shape)
            self.assertEqual(data["pre"].size, 4096)

    def test_reject_replacement_and_tampering(self):
        with patch.object(fresh.timing, "CudaMeter", side_effect=AssertionError):
            with self.assertRaises(FileExistsError):
                fresh.record(self.records, self.cache)
        path = self.records/"food_h2d_0.npz"
        saved = path.read_bytes()
        try:
            path.write_bytes(saved+b"x")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                fresh.verify(self.records)
        finally:
            path.write_bytes(saved)

    def test_bad_scale_hashes_and_elapsed(self):
        ref = fresh._reference("letters")
        index = fresh._index(self.records)
        meta, elapsed = index["letters", 0]
        for field in ("received_sha256", "outgoing_sha256"):
            index["letters", 0] = dict(meta, **{field: "0"*64}), elapsed
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                fresh._read(self.records, "letters", 0, ref, index)
        index["letters", 0] = dict(meta, scale=dict(meta["scale"], slope=-1)), elapsed
        with self.assertRaisesRegex(ValueError, "slope"):
            fresh._read(self.records, "letters", 0, ref, index)
        index["letters", 0] = meta, .001
        with self.assertRaisesRegex(ValueError, "interval"):
            fresh._read(self.records, "letters", 0, ref, index)

    def test_zip_repeatability(self):
        a, b = self.folder/"one.zip", self.folder/"two.zip"
        self.assertEqual(fresh._pack(self.records, a), fresh._pack(self.records, b))
        with ZipFile(a) as archive:
            self.assertEqual(len(archive.namelist()), 21)
            self.assertEqual(len(json.loads(archive.read("manifest.json"))), 10)
        with self.assertRaises(FileExistsError):
            fresh._pack(self.records, b)
