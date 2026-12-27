"""Verify the frozen report interface with no external recordings or GPU access."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from adaptive_study import measurements as m
from physical_study import audit


class MeasurementTests(unittest.TestCase):
    def test_published_roster_and_selection(self):
        self.assertEqual((len(m.GPU_TAGS), len(m.RADIO_TAGS), len(set(m.TAGS))), (4, 14, 18))
        self.assertEqual((m.FIT, m.CAL), (1024, 1280))
        for tag in m.TAGS:
            report, data = m._published(tag)
            n = 1 if tag.startswith("pluto_") else 5
            width = 1120 if tag.startswith("arof_") else 1024
            self.assertEqual(data["ids"].shape, (n, width))
            self.assertEqual(np.unique(data["ids"]).size, n*width)
            self.assertEqual(len(report["runs"]), n)
            self.assertEqual("alternative/sent" in data, tag.endswith("_ordered"))
            val = {k[4:]: v for k, v in data.items() if k.startswith("val/")}
            test = {k[5:]: v for k, v in data.items() if k.startswith("test/")}
            audit._verify_validation(report["runs"], val, test)
        with self.assertRaises(ValueError):
            next(m.runs("../unknown"))

    def test_cache_integrity(self):
        z = np.arange(12, dtype=float).reshape(4, 3)
        x = z+1
        run = dict(outgoing_sha256=m.feature_digest(z), received_sha256=m.feature_digest(x))
        with TemporaryDirectory() as work, patch.object(m, "_decode", return_value=(z, x)) as decoder:
            def read(cache=work):
                return m._pair("fixture", 0, run, z.shape, cache, None)
            read()
            a, b = read()
            self.assertEqual(decoder.call_count, 1)
            np.testing.assert_array_equal(a, z)
            np.testing.assert_array_equal(b, x)
            self.assertFalse(a.flags.writeable or b.flags.writeable)
            path = Path(work)/"fixture_0.npz"
            with np.load(path, allow_pickle=False) as data:
                self.assertEqual(set(data.files), {"x", "z"})
            for bad_z, bad_x in ((z+1, x), (z, x+1), (z.ravel(), x), (z, x.astype("f4"))):
                np.savez(path, z=bad_z, x=bad_x)
                with self.assertRaises(ValueError):
                    read()
            self.assertEqual(decoder.call_count, 1)
            read(None)
            self.assertEqual(decoder.call_count, 2)

    def test_repeat_alignment(self):
        # The published decision archives are part of the repository. Bypass
        # only raw score recovery to check row indexing in a clean checkout.
        for tag in ("food_h2d", "arof_21_matched", "pluto_25p5_ordered"):
            report, data = m._published(tag)
            with patch.object(m, "_pair", return_value=(None, None)):
                rows = list(m.runs(tag, cache=None))
            for i, (row, old) in enumerate(zip(rows, report["runs"], strict=True)):
                self.assertEqual((row["rep"], row["seed"]), (i, m.SEEDS[i]))
                self.assertEqual(row["methods"], old["methods"])
                self.assertEqual(row["selected"], old["selected"])
                for key in ("ids", "labels", "blocks"):
                    np.testing.assert_array_equal(row[key], data[key][i])
                for group in ("test", "val"):
                    for name, vec in row[group].items():
                        self.assertFalse(vec.flags.writeable)
                        np.testing.assert_array_equal(vec, data[group+"/"+name][i])
                if tag.endswith("_ordered"):
                    np.testing.assert_array_equal(row["direct"], data["alternative/sent"][i])
                else:
                    self.assertIsNone(row["direct"])
