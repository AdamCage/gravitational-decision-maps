"""Recompute the development screen from saved decisions without downloading images."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from .development import compare, MAX_BYTES


def require(value):
    if not value:
        raise ValueError("Inconsistent development archive")


def verify(path):
    report = json.loads(path.read_text(encoding="utf-8"))
    archive = path.with_suffix(".npz")
    require(sha256(archive.read_bytes()).hexdigest() == report["predictions_sha256"])
    names = {f"{a}/{b}/{c}" for a in ("dinov2_s", "clip_b16")
             for b in ("gaussian_blur", "speckle_noise") for c in ("feature", "score")}
    require(set(report["results"]) == names)
    with np.load(archive, allow_pickle=False) as data:
        ids = [data[k] for k in ("train", "val", "test")]
        require([len(v) for v in ids] == [1024, 256, 5000])
        u = np.unique(np.concatenate(ids))
        require(len(u)==6280 and u.min()>=0 and u.max()<10000)
        y = data["labels"]
        require(np.array_equal(np.bincount(y),np.full(100,50)))
        n = 0
        for key in sorted(names):
            group = report["results"][key]
            rows = group["methods"]
            shortlist = ["identity", "offset", "direct", "residual", "krr", "attention"]
            mandatory = set(shortlist) | {"compact_0","compact_1","compact_2"}
            mandatory.update(f"cells_{i}_{j}_{r}" for i in [32,128,512]
                             for j in ["keys","joint","rivals"] for r in [8,32])
            if key.endswith("feature"):
                mandatory.update(["large_0","large_1","large_2"])
            require(set(rows)==mandatory)
            winner = max(shortlist,key=lambda k:(rows[k]["validation_hits"],-rows[k]["bytes"]))
            require(winner == group["competitor"])
            pred = {}
            for k, row in rows.items():
                p, clean = data[key+"/"+k]
                require(p.shape == clean.shape == y.shape and max(p.max(),clean.max())<100)
                require(row["accuracy"] == (p==y).mean())
                require(row["clean_accuracy"] == (clean==y).mean())
                require(row["test_hash"] == sha256(p.astype("<i8").tobytes()).hexdigest())
                require(0 <= row["validation_hits"] <= 256)
                if k.startswith("compact_"):
                    require(0 < row["bytes"] <= MAX_BYTES)
                if k.startswith("large_"):
                    require(row["bytes"] > MAX_BYTES)
                pred[k] = p
                n += 1
            for name, result in group["contrasts"].items():
                a, b = name.split("-")
                require(result == compare(pred[a], pred[b], y, report["seed"]))
            print(key,winner,*(round(rows[k]["accuracy"]*100,2)
                                for k in [winner,"compact_0","compact_1","compact_2"]))
    print(f"Verified {n} sets of changed and clean predictions.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path",type=Path,nargs="?",default=Path(__file__).with_name("memory.json"))
    verify(cli.parse_args().path)
