"""DSADS loader tests. Only synthetic measurements and temporary files are used."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from placement_study import dsads as d


class TestDSADS(unittest.TestCase):
    def test_all_segment_ids_are_unique_and_restart_per_subject(self):
        layout = d._layout()
        names = d._paths(layout)
        self.assertEqual(len(names), 9120)
        self.assertEqual(len(set(names)), len(names))
        self.assertEqual([names[i] for i in (0, 59, 60, 1139, 1140, -1)], [
            "data/a01/p1/s01.txt", "data/a01/p1/s60.txt", "data/a02/p1/s01.txt",
            "data/a19/p1/s60.txt", "data/a01/p2/s01.txt", "data/a19/p8/s60.txt"])
        np.testing.assert_array_equal(layout["time"], np.tile(np.arange(1140), 8))
        np.testing.assert_array_equal(layout["subjects"], np.repeat(np.arange(1, 9), 1140))
        np.testing.assert_array_equal(layout["y"], np.tile(np.repeat(np.arange(19), 60), 8))
        self.assertEqual(d.SITES, ("torso", "right_arm", "right_leg"))
        self.assertEqual(d.WINDOW, 5*d.RATE)

    def test_only_three_accelerometers_are_read_in_xyz_order(self):
        rows = np.arange(125*45, dtype=float).reshape(125, 45) - 1000.25
        expected = np.stack([rows[:, j:j+3] for j in (0, 9, 27)])
        rows[:, [3, 12, 18, 30, 36, 44]] = np.nan
        def read(x):
            stream = BytesIO()
            np.savetxt(stream, x, delimiter=",")
            stream.seek(0)
            return d._window(stream)
        np.testing.assert_array_equal(read(rows), expected, strict=True)
        for bad in (rows[:-1], np.vstack([rows, rows[:1]]), rows[:, :29]):
            with self.assertRaises(ValueError):
                read(bad)
        rows[70, 27] = np.inf
        with self.assertRaises(ValueError):
            read(rows)

    def test_archive_and_window_copy_return_identical_arrays(self):
        with TemporaryDirectory() as root, patch.multiple(d, SUBJECTS=(1, 2), ACTIVITIES=2, SEGMENTS=3):
            base = Path(root)
            path, copy = base / "source.zip", base / "copy.npz"
            names = [f"data/a{a:02d}/p{p}/s{s:02d}.txt"
                     for a in range(1, 3) for p in (1, 2) for s in range(1, 4)]
            rows = np.random.default_rng(42).normal(size=(12, 125, 45))
            with ZipFile(path, "w") as archive:
                for i in reversed(range(12)):  # inventory order carries no timing information
                    stream = BytesIO()
                    np.savetxt(stream, rows[i], delimiter=",")
                    archive.writestr(names[i], stream.getvalue())
            x = rows.reshape(12, 125, 5, 9)[..., :6].reshape(12, 125, 30)
            source = dict(X=x.transpose(0, 2, 1).astype("f4"), y=np.repeat([0, 1], 6),
                          person=np.tile(np.repeat([1, 2], 3), 2))
            np.savez(copy, **source)
            batch = d._from_windows(copy)
            raw = d._build(path)
            for field in d.FIELDS:
                np.testing.assert_array_equal(batch[field], raw[field], strict=True)
            self.assertEqual(batch["signals"].shape, (3, 12, 125, 3))
            self.assertEqual(batch["signals"].dtype, np.float64)
            cache = base / "cache.npz"
            with patch.multiple(d, ROOT=base, CACHE=cache, ARCHIVE=path,
                                ARCHIVE_SHA256=sha256(path.read_bytes()).hexdigest(),
                                DATA_SHA256=d._digest(batch)), patch.object(d, "urlopen") as net:
                d.load(uci=True)
                loaded = d.load()
                net.assert_not_called()
                for field in d.FIELDS:
                    np.testing.assert_array_equal(loaded[field], raw[field], strict=True)
                loaded["signals"][1, 0, 2, 0] += 1
                np.savez(cache, **loaded)
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    d.load()
                loaded["time"][0] += 1
                with self.assertRaisesRegex(ValueError, "time"):
                    d._validate(loaded)
            for key in ("person", "y"):
                np.savez(copy, **{**source, key: source[key][::-1]})
                with self.assertRaisesRegex(ValueError, "order"):
                    d._from_windows(copy)
            with ZipFile(path, "a") as archive:
                archive.writestr("data/a01/p1/s99.txt", b"")
            with self.assertRaisesRegex(ValueError, "unexpected DSADS segments"):
                d._build(path)

    def test_metadata_identifies_archive_and_device_channels(self):
        manifest = dict(source_url=d.URL, source_sha256=d.ARCHIVE_SHA256)
        channels = [f"unit{i}_{sensor}_{axis}" for i in range(1, 6)
                    for sensor in ("acc", "gyro") for axis in "xyz"]
        meta = dict(rate_hz=25, length=125, seconds=5, channels=channels,
                    classes=list(range(19)), files={"windows.npz": {"windows": 9120}})
        with TemporaryDirectory() as root:
            path = Path(root)
            (path / "windows").mkdir()
            (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            windows = path / "windows/windows.json"
            windows.write_text(json.dumps(meta), encoding="utf-8")
            with patch.object(d, "_mirror_file", side_effect=lambda key: path/key):
                d._metadata()
                channels[18] = "unit5_acc_x"
                windows.write_text(json.dumps(meta), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "channels"):
                    d._metadata()

    def test_failed_download_is_not_cached_and_bad_cache_is_rejected(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "fixture"
            digest = sha256(b"abcdef").hexdigest()
            for payload in (b"abc", b"ABCDEF", b"abcdefg"):
                with patch.object(d, "urlopen", return_value=BytesIO(payload)):
                    with self.assertRaises(ValueError):
                        d._file("fixture", path, digest, 6)
                    self.assertEqual(list(path.parent.iterdir()), [])
            with patch.object(d, "urlopen", return_value=BytesIO(b"abcdef")) as net:
                self.assertEqual(d._file("fixture", path, digest, 6).read_bytes(), b"abcdef")
                path.write_bytes(b"ABCDEF")
                with self.assertRaises(ValueError):
                    d._file("fixture", path, digest, 6)
                net.assert_called_once()


if __name__ == "__main__":
    unittest.main()
