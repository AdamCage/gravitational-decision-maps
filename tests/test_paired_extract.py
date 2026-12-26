"""Synthetic archive checks. No external data, GPU, Pillow, timm or PyTorch."""

import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest

import numpy as np

from paired_study import extract as ex


def food():
    # Nonalphabetical JSON keys and reversed file order are intentional.
    return {
        "food-101/meta/train.json": b'{"z":["z/2","z/1","z/3"],"a":["a/1"]}',
        "food-101/meta/test.json": b'{"a":["a/2","a/3","a/4"],"z":["z/4"]}',
        "food-101/images/z/2.jpg": b"B",
        "food-101/images/z/1.jpg": b"A",
        "food-101/images/z/3.jpg": b"A",
        "food-101/images/a/1.jpg": b"C",
        "food-101/images/a/2.jpg": b"B",
        "food-101/images/a/3.jpg": b"D",
        "food-101/images/a/4.jpg": b"D",
        "food-101/images/z/4.jpg": b"E",
    }


def aircraft():
    prefix = "fgvc-aircraft-2013b/data/"
    return {
        prefix + "variants.txt": b"Z plane\nA jet\n",
        prefix + "images_variant_train.txt": b"002 A jet\n001 Z plane\n",
        prefix + "images_variant_val.txt": b"006 A jet\n003 Z plane\n",
        prefix + "images_variant_test.txt": b"004 Z plane\n005 A jet\n",
        **{prefix + f"images/{i:03}.jpg": bytes([v]) for i, v in enumerate(b"ABCCDB", 1)},
    }


def decode(data):
    return np.frombuffer(data, dtype=np.uint8)


def encode(batch):
    return np.repeat(batch.astype(np.float32), 384, axis=1)


class PairedExtractTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.archive = self.root / "synthetic.tar.gz"
        self.out = self.root / "features"

    def pack(self, files):
        with tarfile.open(self.archive, "w:gz") as tar:
            for name, content in reversed(list(files.items())):
                item = tarfile.TarInfo("./" + name)
                item.size = len(content)
                tar.addfile(item, io.BytesIO(content))

    def build(self, source="food", encoder=encode, **kwargs):
        return ex.build(source, self.archive, self.out, encoder, {"id": "test"},
                        batch_size=2, workers=2, decoder=decode,
                        validate=lambda *_: None, **kwargs)

    def test_food_archive_order_hashes_and_exclusions(self):
        files = food()
        self.pack(files)
        sha = hashlib.sha256(self.archive.read_bytes()).hexdigest()
        self.build(expected_sha=sha)
        info = json.loads((self.out / "food.json").read_text(encoding="utf-8"))
        npz = self.out / "food.npz"
        self.assertEqual(info["archive"]["sha256"], sha)
        self.assertEqual(info["npz_sha256"], hashlib.sha256(npz.read_bytes()).hexdigest())
        self.assertEqual(info["classes"], ["a", "z"])
        self.assertEqual(info["splits"]["train"], {"raw": 4, "kept": 3})
        self.assertEqual(info["splits"]["test"], {"raw": 4, "kept": 2})
        self.assertEqual([(r["dropped"]["split"], r["dropped"]["index"]) for r in info["excluded"]],
                         [("train", 2), ("test", 0), ("test", 2)])
        conflict = info["excluded"][1]
        self.assertEqual((conflict["kept"]["label"], conflict["dropped"]["label"]), (1, 0))
        with np.load(npz, allow_pickle=False) as data:
            self.assertEqual(set(data.files), {f"{k}_{s}" for k in ("x", "y", "ids", "sha")
                                               for s in ("train", "test")})
            for s, order, y in (("train", b"BAC", [1, 1, 0]), ("test", b"DE", [0, 1])):
                x, ids, hashes = data[f"x_{s}"], data[f"ids_{s}"], data[f"sha_{s}"]
                self.assertEqual(x.shape, (len(order), 384))
                self.assertEqual(x.dtype, np.float32)
                self.assertEqual(x[:, 0].tolist(), list(order))
                self.assertEqual(data[f"y_{s}"].dtype, np.int64)
                self.assertEqual(data[f"y_{s}"].tolist(), y)
                self.assertEqual(ids.dtype.kind, "U")
                self.assertEqual(hashes.tolist(), [hashlib.sha256(files[p]).hexdigest() for p in ids])
            for k in ("ids", "sha"):
                self.assertEqual(len(set(data[k + "_train"]) | set(data[k + "_test"])), 5)
        with self.assertRaises(FileExistsError):
            self.build()

    def test_aircraft_train_then_val_and_variant_labels(self):
        self.pack(aircraft())
        info = self.build("aircraft")
        self.assertEqual(info["classes"], ["Z plane", "A jet"])
        self.assertEqual(info["rows"], {"train": 3, "test": 1})
        self.assertEqual([r["kept"]["split"] for r in info["excluded"]], ["train", "val"])
        with np.load(self.out / "aircraft.npz", allow_pickle=False) as data:
            self.assertEqual([Path(p).stem for p in data["ids_train"]], ["002", "001", "003"])
            self.assertEqual(data["x_train"][:, 0].tolist(), list(b"BAC"))
            self.assertEqual(data["y_train"].tolist(), [1, 0, 0])
            self.assertEqual(data["x_test"][:, 0].tolist(), list(b"D"))
            self.assertEqual(data["y_test"].tolist(), [1])

    def test_reject_incomplete_or_wrong_archive(self):
        files = food()
        del files["food-101/images/z/4.jpg"]
        self.pack(files)
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            self.build(expected_sha="0" * 64)
        with self.assertRaisesRegex(ValueError, "Missing JPEG"):
            self.build()
        with self.assertRaisesRegex(ValueError, "Unexpected food"):
            ex.build("food", self.archive, self.out, encode, {})
        del files["food-101/meta/test.json"]
        self.pack(files)
        with self.assertRaisesRegex(ValueError, "Missing metadata"):
            self.build()
        self.assertFalse(any(self.out.iterdir()))

    def test_reject_invalid_features_before_publication(self):
        self.pack(food())
        for encoder in (lambda b: encode(b) * np.nan, lambda b: encode(b)[:, :-1],
                        lambda b: encode(b).astype(np.float16)):
            with self.assertRaisesRegex(ValueError, "Invalid DINOv2"):
                self.build(encoder=encoder)
        self.assertFalse(any(self.out.iterdir()))

    def test_resize_rounding_and_orientation(self):
        # 259 -> 17.5 rounds to 18, 257 -> 16.5 rounds to 16.
        self.assertEqual(ex.crop_size(256, 259), ((256, 259), (16, 18, 240, 242)))
        self.assertEqual(ex.crop_size(257, 256), ((257, 256), (16, 16, 240, 240)))
        self.assertEqual(ex.crop_size(600, 400), ((384, 256), (80, 16, 304, 240)))


if __name__ == "__main__":
    unittest.main()
