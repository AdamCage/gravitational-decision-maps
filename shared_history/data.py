"""Materialize disjoint labeled enrollment, unlabeled calibration, and evaluation sets."""
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from gdm_estimators.packet import features, PacketEncoder

ROOT = Path(__file__).resolve().parents[1]
SETS = ("dsads", "mhealth", "ideal", "shift")
KEYS = tuple(f"{name}_{i}" for name in SETS for i in range(2))


def packets(parts, labels, people):
    rows = (("x", "enroll"), ("h", "history"), ("q", "query"))
    result = {"people": np.array(people)}
    for j, (field, index) in enumerate(rows):
        stack = np.stack if field == "h" else np.concatenate
        result[field] = stack([p[j][0] for p in parts]).astype("u1")
        result[index] = stack([p[j][1] for p in parts])
    sizes = np.array([len(p[0][0]) for p in parts])
    result["groups"] = np.repeat(people, sizes)
    result["sizes"] = np.array([len(p[2][0]) for p in parts])
    result["y"] = labels[result["enroll"]]
    result["truth"] = labels[result["query"]]
    ids = np.concatenate([result[k].ravel() for _, k in rows])
    if len(np.unique(ids)) != len(ids) or result["h"].shape != (len(parts), 64, 3):
        raise ValueError("Overlapping samples or insufficient calibration")
    return result


def prior(source, fold):
    root = ROOT / "placement_study/results"
    parts = []
    with np.load(root / f"{source}_{fold}.npz") as r, np.load(root / "truth.npz") as truth:
        offset = 0
        for i, size in enumerate(r["sizes"]):
            t = np.arange(offset, offset+size)
            a, b = np.split(t, [size//2])
            x, idx = r["query"], r["index"]
            parts.append(((x[a], idx[a]), (r["history"][i], r["history_index"][i]),
                          (x[b], idx[b])))
            offset += size
        return packets(parts, truth[source], r["people"])


def prepare():
    from .realdisp import load
    for name in SETS[:2]:
        for j in range(2):
            yield f"{name}_{j}", prior(name, j)
    d = load()
    u, y, session = (d[k] for k in ("subjects", "y", "session"))
    people = np.split(np.unique(u), 2)
    with threadpool_limits(limits=1):
        signal = features(d["signals"])
        for j in range(2):
            train = np.isin(u, people[j]) & (session == 0)
            model = PacketEncoder().fit(signal[train], y[train], subjects=u[train])
            z = model.transform(signal)
            for name in SETS[2:]:
                chunks = []
                for user in people[1-j]:
                    take = lambda s: np.flatnonzero((u == user) & (session == s))
                    first = np.random.default_rng(945321 + int(user)).permutation(take(0))
                    if name == "ideal":
                        h, a, b = np.split(first, [64, 64+(len(first)-64)//2])
                    else:
                        a = first
                        second = np.random.default_rng(945421 + int(user)).permutation(take(1))
                        h, b = np.split(second, [64])
                    chunks.append(tuple((z[idx], idx) for idx in (a, h, b)))
                yield f"{name}_{j}", packets(chunks, y, people[1-j])
