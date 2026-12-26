"""Build a frozen DINOv2-S source cache from a local archive, after public lock."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
from importlib.metadata import version
import io
import json
import mmap
import os
from pathlib import Path, PurePosixPath
import platform
import tarfile
import tempfile
from typing import NamedTuple

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / ".research" / "paired"
MODEL = "vit_small_patch14_dinov2.lvd142m"
REVISION = "4610ca143709d58a633b6397a74412c2c3842454"
WEIGHTS_SHA = "04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081"
WEIGHTS = (ROOT / ".research/q1/data/hf_cache/hub" / f"models--timm--{MODEL}"
           / "snapshots" / REVISION / "model.safetensors")
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
FOOD = "food-101"
AIR = "fgvc-aircraft-2013b/data"
ARCHIVES = {"food": "food-101.tar.gz", "aircraft": "fgvc-aircraft-2013b.tar.gz"}
SPLITS = {"food": ("train", "test"), "aircraft": ("train", "val", "test")}
METADATA = {
    "food": [f"{FOOD}/meta/{s}.json" for s in SPLITS["food"]],
    "aircraft": [f"{AIR}/variants.txt", *(f"{AIR}/images_variant_{s}.txt" for s in SPLITS["aircraft"])],
}


class Image(NamedTuple):
    offset: int
    size: int
    sha: str


class Row(NamedTuple):
    split: str
    index: int
    id: str
    label: int


def digest(path):
    with open(path, "rb") as f:
        return file_digest(f, "sha256").hexdigest()


def read_archive(source, path, spool):
    """Scan once into a temporary flat JPEG store. No tar paths are materialized."""
    meta, index = {}, {}
    prefix = (FOOD if source == "food" else AIR) + "/images/"
    with tarfile.open(path, "r|gz", bufsize=256 * 1024, stream=True) as archive:
        for item in archive:
            name = item.name.removeprefix("./")
            jpeg = name.startswith(prefix) and name.endswith(".jpg")
            if not jpeg and name not in METADATA[source]:
                continue
            if (not item.isfile() or name in meta or name in index or ".." in PurePosixPath(name).parts
                    or "\\" in name or not 0 < item.size <= 64 * 1024**2):
                raise ValueError(f"Bad or repeated archive entry: {name}")
            with archive.extractfile(item) as f:
                data = f.read()
            if jpeg:
                index[name] = Image(spool.tell(), len(data), sha256(data).hexdigest())
                spool.write(data)
            else:
                meta[name] = data
    spool.flush()
    if set(meta) != set(METADATA[source]):
        raise ValueError(f"Missing metadata: {sorted(set(METADATA[source]) - set(meta))}")
    return meta, index


def annotations(source, meta):
    """Mirror torchvision Food101 and FGVCAircraft(annotation_level='variant')."""
    parts = {}
    if source == "food":
        classes = None
        for split in SPLITS[source]:
            labels = json.loads(meta[f"{FOOD}/meta/{split}.json"])
            if classes is None:
                classes = sorted(labels)
            if classes != sorted(labels):
                raise ValueError("Inconsistent Food-101 classes")
            # Only the class indices are sorted. Row order is JSON insertion order.
            by_name = {s: i for i, s in enumerate(classes)}
            parts[split] = [(f"{FOOD}/images/{rel}.jpg", by_name[label])
                            for label, paths in labels.items() for rel in paths]
    else:
        classes = [s.strip() for s in meta[f"{AIR}/variants.txt"].decode().splitlines()]
        by_name = {s: i for i, s in enumerate(classes)}
        if "" in by_name or len(by_name) != len(classes):
            raise ValueError("Invalid variant list")
        for split in SPLITS[source]:
            parts[split] = []
            for line in meta[f"{AIR}/images_variant_{split}.txt"].decode().splitlines():
                image, label = line.strip().split(" ", 1)
                parts[split].append((f"{AIR}/images/{image}.jpg", by_name[label]))
    return classes, parts


def check_counts(source, classes, parts):
    expected = {"food": (101, 75750, 25250), "aircraft": (100, 3334, 3333, 3333)}
    counts = (len(classes), *(len(parts[s]) for s in SPLITS[source]))
    if counts != expected[source]:
        raise ValueError(f"Unexpected {source} class/split sizes before deduplication: {counts}")
    if source == "food":
        for split, expected_count in (("train", 750), ("test", 250)):
            freq = np.bincount([label for _, label in parts[split]], minlength=len(classes))
            if not np.all(freq == expected_count):
                raise ValueError(f"Unexpected class distribution in {split}")


def unique_rows(source, parts, index):
    """Retain the first official occurrence of each byte digest, independent of labels."""
    keep = {"train": [], "test": []}
    seen, dropped, counts = {}, [], {}
    for split in SPLITS[source]:
        out = keep["test" if split == "test" else "train"]
        before = len(out)
        for i, (name, label) in enumerate(parts[split]):
            if name not in index:
                raise ValueError(f"Missing JPEG: {name}")
            row = Row(split, i, name, label)
            sha = index[name].sha
            if sha in seen:
                dropped.append({"sha256": sha, "kept": seen[sha]._asdict(), "dropped": row._asdict()})
            else:
                seen[sha] = row
                out.append(row)
        counts[split] = {"raw": len(parts[split]), "kept": len(out) - before}
    if not all(keep.values()):
        raise ValueError("An output split is empty")
    return keep, counts, dropped


def crop_size(width, height):
    """Pillow size and crop box matching torchvision Resize(256), CenterCrop(224)."""
    if width <= height:
        w, h = 256, int(256 * height / width)
    else:
        w, h = int(256 * width / height), 256
    x, y = round((w - 224) / 2), round((h - 224) / 2)
    return (w, h), (x, y, x + 224, y + 224)


def decode(raw):
    from PIL import Image as PILImage

    with PILImage.open(io.BytesIO(raw)) as im:
        size, box = crop_size(*im.size)
        resized = im.convert("RGB").resize(size, PILImage.Resampling.BICUBIC)
        return np.asarray(resized.crop(box), dtype=np.uint8)


def load_encoder(weights, device):
    """Use exactly the pinned local checkpoint, including timm's positional resampling."""
    if weights.suffix != ".safetensors" or digest(weights) != WEIGHTS_SHA:
        raise ValueError("Wrong DINOv2-S checkpoint")
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    import timm

    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    net = timm.create_model(MODEL, img_size=224, num_classes=0, pretrained=True,
                            pretrained_cfg_overlay={"file": str(weights)})
    net.to(device).eval().requires_grad_(False)
    mean, std = (torch.tensor(v, device=device).view(1, 3, 1, 1) for v in (MEAN, STD))
    cuda = device == "cuda"

    @torch.inference_mode()
    def encode(batch):
        x = torch.from_numpy(batch).to(device).permute(0, 3, 1, 2).float().div_(255)
        with torch.autocast(device, dtype=torch.float16, enabled=cuda):
            cls = net.forward_features((x - mean) / std)[:, 0]
        return cls.float().cpu().numpy()

    info = {
        "id": MODEL, "revision": REVISION, "weights_sha256": WEIGHTS_SHA,
        "pool": "forward_features[:,0]", "img_size": 224, "l2": False,
        "device": device, "precision": "autocast float16" if cuda else "float32",
        "hardware": torch.cuda.get_device_name() if cuda else platform.processor(),
        "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "versions": {p: version(p) for p in ("Pillow", "timm", "torch", "torchvision", "safetensors")},
    }
    return encode, info


def features(rows, index, store, decoder, encoder, batch_size, workers):
    def read(row):
        img = index[row.id]
        return decoder(store[img.offset:img.offset + img.size])

    x = np.empty((len(rows), 384), dtype=np.float32)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        def schedule(i):
            return [pool.submit(read, row) for row in rows[i:i + batch_size]]

        pending = schedule(0)
        for i in range(0, len(rows), batch_size):
            # Consume in submission order, prefetching at most one more batch.
            batch = np.stack([future.result() for future in pending])
            pending = schedule(i + batch_size)
            block = encoder(batch)
            if block.shape != (len(batch), 384) or block.dtype != np.float32 or not np.isfinite(block).all():
                raise ValueError(f"Invalid DINOv2 features at row {i}")
            x[i:i + len(batch)] = block
    return x


def build(source, archive, output_dir, encoder, model_info, *, expected_sha=None,
          batch_size=192, workers=6, decoder=decode, validate=check_counts):
    if batch_size <= 0 or workers <= 0:
        raise ValueError("Batch size and number of workers must be positive")
    output_dir.mkdir(parents=True, exist_ok=True)
    npz, report = (output_dir / f"{source}.{s}" for s in ("npz", "json"))
    if npz.exists() or report.exists():
        raise FileExistsError(f"Use a fresh output directory for {source}")
    archive_sha = digest(archive)
    if expected_sha and expected_sha.lower() != archive_sha:
        raise ValueError("Archive SHA-256 mismatch")
    arrays = {}
    with tempfile.TemporaryFile(dir=output_dir) as spool:
        meta, index = read_archive(source, archive, spool)
        classes, parts = annotations(source, meta)
        validate(source, classes, parts)
        keep, counts, dropped = unique_rows(source, parts, index)
        with mmap.mmap(spool.fileno(), 0, access=mmap.ACCESS_READ) as store:
            for split, rows in keep.items():
                print(f"{source} {split}: encoding {len(rows)} rows", flush=True)
                arrays[f"x_{split}"] = features(rows, index, store, decoder, encoder, batch_size, workers)
                arrays[f"y_{split}"] = np.asarray([r.label for r in rows], dtype=np.int64)
                arrays[f"ids_{split}"] = np.asarray([r.id for r in rows], dtype=str)
                arrays[f"sha_{split}"] = np.asarray([index[r.id].sha for r in rows], dtype="U64")
    with tempfile.TemporaryDirectory(dir=output_dir) as tmp:
        payload = Path(tmp) / npz.name
        np.savez(payload, **arrays)
        info = {
            "schema": 1, "source": source, "script_sha256": digest(__file__),
            "archive": {"name": archive.name, "bytes": archive.stat().st_size, "sha256": archive_sha},
            "metadata_sha256": {k: sha256(v).hexdigest() for k, v in meta.items()},
            "model": model_info, "python": platform.python_version(), "numpy": np.__version__,
            "platform": platform.platform(), "batch_size": batch_size, "workers": workers,
            "preprocess": {"rgb": True, "resize": "PIL bicubic shorter side 256", "center_crop": 224,
                           "divisor": 255, "mean": MEAN, "std": STD},
            "classes": classes, "splits": counts, "jpeg_members": len(index),
            "deduplication": "first raw JPEG SHA-256 in " + ", ".join(SPLITS[source]),
            "excluded": dropped, "rows": {s: len(rows) for s, rows in keep.items()},
            "npz_sha256": digest(payload),
        }
        manifest = Path(tmp) / report.name
        manifest.write_text(json.dumps(info, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")
        payload.replace(npz)
        manifest.replace(report)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, choices=ARCHIVES)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--sha256", help="Expected SHA-256 of the .tar.gz archive")
    parser.add_argument("--output-dir", type=Path, default=WORK / "features")
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--batch-size", type=int, default=192)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    archive = args.archive or (WORK / "input" / ARCHIVES[args.source])
    encoder, model = load_encoder(args.weights, args.device)
    info = build(args.source, archive, args.output_dir, encoder, model, expected_sha=args.sha256,
                 batch_size=args.batch_size, workers=args.workers)
    print(args.source, info["rows"], info["npz_sha256"])


if __name__ == "__main__":
    main()
