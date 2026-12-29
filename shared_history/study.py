"""Local protocol lock, receiver predictions, finite-law scoring, and replay."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

from gdm_estimators.roster import LOOKUP, PERMS, codes
from .data import ROOT, SETS, KEYS, prepare
from .compare import predict, METHODS
from .ceiling import frontier

OUT = ROOT / "shared_history/results"
FILES = ["shared_history/" + k for k in ("PROTOCOL.md", "data.py", "study.py", "estimator.py",
         "vote.py", "ceiling.py", "compare.py", "realdisp.py")] + [
         "gdm_estimators/packet.py", "gdm_estimators/roster.py", "pyproject.toml", "uv.lock"]
FILES.extend(f"placement_study/results/{name}.npz" for name in (*KEYS[:4], "truth"))


def digest(path):
    data = path.read_bytes()
    if path.suffix != ".npz":
        data = data.replace(b"\r\n", b"\n")
    return sha256(data).hexdigest()


def record(path, doc, create=False):
    if create:
        with path.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(doc, f, sort_keys=True, indent=2, allow_nan=False)
            f.write("\n")
    if json.loads(path.read_bytes()) != doc:
        raise ValueError(f"Mismatch in {path}")
    return digest(path)


def save(path, values, replay):
    if replay:
        with np.load(path) as old:
            if set(values) != set(old.files):
                raise ValueError(f"Inconsistent fields for {path.name}")
            for name in values:
                np.testing.assert_array_equal(values[name], old[name], err_msg=path.name+":"+name)
    else:
        with path.open("xb") as f:
            np.savez_compressed(f, **values)


def score(d, pred):
    counts, hits = [], []
    offset = 0
    histories = set()
    for i, size in enumerate(d["sizes"]):
        z = codes(d["q"][offset:offset+size])
        y = d["truth"][offset:offset+size]
        offset += size
        c = np.zeros((64, int(d["truth"].max())+1), dtype=np.int64)
        np.add.at(c, (z, y), 1)
        counts.append(c)
        good = np.zeros(len(METHODS), dtype=np.int64)
        for g, p in enumerate(PERMS):
            hist = np.bincount(codes(d["h"][i][:, p]), minlength=64)
            histories.add(tuple(hist))
            good += (pred[i, g][:, LOOKUP[g, z]] == y).sum(axis=1)
        hits.append([Fraction(int(k), int(size)*6) for k in good])
    if offset != len(d["truth"]):
        raise ValueError("Wrong number of evaluation rows")
    bounds = frontier(np.stack(counts))
    mean = [sum(a)/len(hits) for a in zip(*hits, strict=True)]
    names = list(METHODS) + [f"B{k+1}" for k in range(len(hits))]
    values = dict(zip(names, [*mean, *bounds], strict=True))
    for label in ("hard", "pooled", "blind"):
        if values[label] > bounds[0]:
            raise RuntimeError(f"Impossible aligned accuracy for {label}")
    if max(mean) > bounds[-1]:
        raise RuntimeError("Impossible personalized accuracy")
    return values, dict(people=d["people"].tolist(), n=len(d["truth"]),
                        enroll=len(d["y"]), unique=len(histories), sizes=d["sizes"].tolist(),
                        per_person=[dict(zip(METHODS, map(str, row))) for row in hits],
                        exact={k:str(v) for k, v in values.items()})


def evaluate(out):
    doc, values = {}, {}
    for key in KEYS:
        with np.load(out/f"{key}.npz") as d, np.load(out/f"{key}_pred.npz") as p:
            values[key], doc[key] = score(d, p["pred"])
            doc[key]["routes"] = p["routes"].tolist()
            doc[key]["fit"] = p["fit"].tolist()
    doc["mean"] = {}
    for name in SETS:
        left, right = (values[f"{name}_{j}"] for j in range(2))
        mean = {k:(left[k]+right[k])/2 for k in left}
        doc["mean"][name] = {k:str(v) for k,v in mean.items()}
        print(name, " ".join(f"{k}={100*float(v):.4f}" for k,v in mean.items()))
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("lock", "prepare", "predict", "score", "replay", "raw"))
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    step, out = args.step, args.out
    if step == "lock":
        out.mkdir(parents=True, exist_ok=True)
    prev = record(out/"lock.json", {p:digest(ROOT/p) for p in FILES}, step == "lock")
    if step == "lock":
        return
    if step in ("prepare", "raw"):
        for key, block in prepare():
            save(out/f"{key}.npz", block, step == "raw")
    hashes = {key:digest(out/f"{key}.npz") for key in KEYS}
    prev = record(out/"packets.json", {"lock":prev, **hashes}, step == "prepare")
    if step in ("prepare", "raw"):
        return
    if step in ("predict", "replay"):
        for key in KEYS:
            with np.load(out/f"{key}.npz") as data, threadpool_limits(limits=1):
                # The only arrays passed to any fit or prediction.
                values = predict(data["x"], data["y"], data["groups"], data["h"])
                save(out/f"{key}_pred.npz", values, step == "replay")
    hashes = {key:digest(out/f"{key}_pred.npz") for key in KEYS}
    prev = record(out/"predictions.json", {"packets":prev, **hashes}, step == "predict")
    if step != "predict":
        record(out/"scores.json", {"predictions":prev, **evaluate(out)}, step == "score")


if __name__ == "__main__":
    main()
