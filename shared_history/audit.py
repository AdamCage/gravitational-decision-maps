"""Independent finite-law arithmetic for the sealed shared-table experiment.

Run python -B -m shared_history.audit. Only NumPy and the standard library
are needed. The default check works from results/ alone. --sources also
checks earlier packet archives and the original cached REALDISP window IDs
and labels. No model or preprocessing code from the project is imported.
"""
import argparse
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
from itertools import permutations, product
import json
from math import lcm, prod
from pathlib import Path

import numpy as np


OUT = Path(__file__).resolve().parent / "results"
SOURCES = ("dsads", "mhealth", "ideal", "shift")
METHODS = ("vote", "hard", "pooled", "personal", "mixture", "roster", "forest",
           "blind", "true_vote", "true_personal")
ORDERS = tuple(permutations(range(3)))
STATES = np.array(list(product(range(4), repeat=3)))
CLASSES = {"dsads": 19, "mhealth": 12, "ideal": 33, "shift": 33}
# Window counts in the source files, in person order. Empty second sessions
# mark the two archived single-recording sources.
RECORDS = {
    "dsads": [(i, 1140, 0) for i in range(1, 9)],
    "mhealth": [(i, n, 0) for i, n in enumerate((343, 348, 346, 346, 332, 315, 335, 326, 335, 329), 1)],
    "ideal": list(zip((1, 2, 3, 4, 5, 8, 9, 10, 11, 12),
                      (442, 438, 382, 333, 448, 401, 455, 455, 495, 493),
                      (481, 474, 446, 435, 454, 404, 458, 448, 413, 390), strict=True)),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    raw = path.read_bytes()
    if path.suffix != ".npz":
        raw = raw.replace(b"\r\n", b"\n")
    return sha256(raw).hexdigest()


def read_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def aligned_codes(rows):
    """Apply each of the six permutations to actual rows, in the forward direction."""
    x = rows.astype(np.int64)
    return np.array([16*x[:, a] + 4*x[:, b] + x[:, c] for a, b, c in ORDERS])


MAP = aligned_codes(STATES)


def source_ids(source, fold):
    layout = RECORDS["ideal" if source == "shift" else source]
    start = 0
    for i, (user, n, self_n) in enumerate(layout):
        first = np.arange(start, start+n)
        second = np.arange(start+n, start+n+self_n)
        start += n+self_n
        if (i < len(layout)//2) != (fold == 1):
            continue
        seed = {"dsads": 273273, "mhealth": 273673}.get(source, 945321)
        order = np.random.default_rng(seed+user).permutation(first)
        if source == "shift":
            target = np.random.default_rng(945421+user).permutation(second)
            yield user, order, target[:64], target[64:]
        else:
            cut = 64+(n-64)//2
            yield user, order[64:cut], order[:64], order[cut:]


def verify_ids(d, source, fold):
    expected = list(source_ids(source, fold))
    same = np.testing.assert_array_equal
    same(d["people"], [p for p, *_ in expected])
    same(d["groups"], np.concatenate([np.full(len(e), p) for p, e, _, _ in expected]))
    same(d["sizes"], [len(q) for _, _, _, q in expected])
    same(d["enroll"], np.concatenate([r[1] for r in expected]))
    same(d["history"], np.stack([r[2] for r in expected]))
    same(d["query"], np.concatenate([r[3] for r in expected]))
    all_ids = np.r_[d["enroll"], d["history"].ravel(), d["query"]]
    require(len(set(all_ids)) == len(all_ids), "Duplicate or overlapping enrollment/history/query IDs")
    for x, idx in (("x", "enroll"), ("h", "history"), ("q", "query")):
        a = d[x]
        require(a.shape == d[idx].shape+(3,) and a.dtype.kind in "iu" and 0 <= a.min() <= a.max() < 4,
                f"Invalid packets in {x}")
    for y, idx in (("y", "enroll"), ("truth", "query")):
        require(d[y].shape == d[idx].shape and d[y].dtype.kind in "iu" and
                np.array_equal(np.unique(d[y]), np.arange(CLASSES[source])), f"Invalid labels in {y}")
    return set(all_ids)


def check_source(d, source, fold, root, lock):
    """Optional row-level trace to the two earlier archives and REALDISP metadata."""
    same = np.testing.assert_array_equal
    if source in ("ideal", "shift"):
        path = root/".research/shared_history/realdisp/windows_2s.npz"
        with np.load(path, allow_pickle=False) as real:
            for field, groups in (("enroll", d["groups"]), ("history", np.repeat(d["people"], 64)),
                                  ("query", np.repeat(d["people"], d["sizes"]))):
                idx = d[field].ravel()
                same(real["subjects"][idx], groups)
                same(real["session"][idx], int(source == "shift" and field != "enroll"))
            labels = real["y"]
    else:
        def previous(file):
            name = "placement_study/results/"+file+".npz"
            require(digest(root/name) == lock[name], f"Changed earlier {name}")
            return read_npz(root/name)
        old = previous(f"{source}_{fold}")
        labels = previous("truth")[source]
        same(old["people"], d["people"])
        same(old["history_index"], d["history"])
        same(old["history"], d["h"])
        require(not np.intersect1d(old["train_subjects"], d["people"]).size, "Encoder overlap")
        pos = {k: i for i, k in enumerate(old["index"])}
        for key, block in (("enroll", "x"), ("query", "q")):
            same(old["query"][[pos[k] for k in d[key]]], d[block])
    same(labels[d["enroll"]], d["y"])
    same(labels[d["query"]], d["truth"])


def check_reuse(ideal, shift):
    """The same ideal rows must recur in shift *enrollment*, never in self evaluation."""
    pos = {k: i for i, k in enumerate(shift["enroll"])}
    for name, packet, label in (("enroll", "x", "y"), ("history", "h", None), ("query", "q", "truth")):
        idx = [pos[k] for k in ideal[name].ravel()]
        np.testing.assert_array_equal(ideal[packet].reshape(-1, 3), shift["x"][idx])
        if label:
            np.testing.assert_array_equal(ideal[label], shift["y"][idx])


def masses(rows, labels, sizes, classes):
    """Each person's six integer joint tables have the same total."""
    common = lcm(*map(int, sizes))
    require(common*len(sizes) < 2**63, "Scaled integer mass exceeds the audited range")
    out = []
    left = 0
    for n in map(int, sizes):
        y = labels[left:left+n]
        views = aligned_codes(rows[left:left+n])
        cells = [np.bincount(classes*z+y, minlength=64*classes).reshape(64, classes) for z in views]
        out.append(np.array(cells) * (common//n))
        left += n
    require(left == len(labels) == len(rows), "Truncated profiles")
    return np.stack(out), common*len(sizes)


def all_alignments(mass, members):
    """Enumerate all 6**m orientations without fixing a reference person."""
    best = -1
    for assignment in product(range(6), repeat=len(members)):
        pool = sum(mass[i, r] for i, r in zip(members, assignment, strict=True))
        score = int(pool.max(axis=1).sum())
        if score > best:
            best, routes, table = score, assignment, pool.argmax(axis=1)
    return best, routes, table


def bounds(mass, denominator):
    """Enumerate set partitions via restricted growth strings, without subset DP."""
    m = len(mass)

    @lru_cache(None)
    def hits(members):
        return all_alignments(mass, members)[0]

    values = [0]*m
    for tail in product(range(m), repeat=m-1):
        ids = (0, *tail)
        if any(v > max(ids[:j])+1 for j, v in enumerate(tail, 1)):
            continue
        last = max(ids)
        score = sum(hits(tuple(i for i, group in enumerate(ids) if group == k))
                    for k in range(last+1))
        values[last] = max(values[last], score)
    require(min(values) > 0 and values == sorted(values), "Nonmonotone table bounds")
    return {f"B{i}": F(v, denominator) for i, v in enumerate(values, 1)}


def votes(table, routes):
    a, b, c = table[MAP[np.asarray(routes)]].transpose(1, 0, 2)
    return np.where(a == b, b, np.where(a == c, a, np.where(b == c, b, np.minimum.reduce([a, b, c]))))


def fit_tables(d, p, classes):
    users = d["people"]
    sizes = [np.count_nonzero(d["groups"] == u) for u in users]
    mass, denom = masses(d["x"], d["y"], sizes, classes)
    hard, order, first = all_alignments(mass, tuple(range(len(users))))
    raw = mass[:, 0]
    pooled = raw.sum(axis=0).argmax(axis=1)
    tables = [first, pooled] + [np.where(a.any(axis=1), a.argmax(axis=1), pooled) for a in raw]
    # All ordered triples, independently of multiset generation in the fit.
    triples = np.array(list(product(range(6), repeat=3)))
    best = -1
    for table in tables:
        pred = votes(table, triples)
        scores = np.array([a[np.arange(64), pred].sum(axis=1) for a in raw])
        score = int(scores.max(axis=1).sum())
        if score > best:
            best, winner, routes = score, table, triples[scores.argmax(axis=1)]
    np.testing.assert_array_equal(winner, p["table"])
    np.testing.assert_array_equal(routes, p["routes"])
    np.testing.assert_array_equal(p["fit"], [best/denom, hard/denom])
    require(best >= hard, "Training hard fallback failed")
    counts = np.stack([a//(denom//len(users)//n) for a, n in zip(raw, sizes, strict=True)])
    return counts, first[MAP[list(order)]], votes(winner, routes)


def selector(marginal, h):
    """Direct products of sequential probabilities with a quarter count per code."""
    histograms = [np.bincount(z, minlength=64) for z in aligned_codes(h)]
    weights, support = [], []
    for row in marginal:
        denom = prod(4*(int(row.sum())+16+i) for i in range(len(h)))
        for freq in histograms:
            num = prod(4*(int(row[x])+t)+1 for x in np.flatnonzero(freq) for t in range(freq[x]))
            weights.append(F(num, denom))
            support.append(bool(np.all(row[freq > 0] > 0)))
    if any(support):
        weights = [w if ok else F(0) for w, ok in zip(weights, support, strict=True)]
    scale = sum(weights)
    return np.array([float(w/scale) for w in weights]).reshape(-1, 6), histograms


def rederive(counts, hard, vote, histories, pred):
    """Reconstruct eight prediction tables. Roster and forest remain frozen inputs."""
    marginal = counts.sum(axis=-1)
    pool = sum(c/c.sum() for c in counts)/len(counts)
    prior = pool.sum(axis=0)
    base = 6400*pool + prior
    base /= base.sum(axis=1, keepdims=True)
    conditional = (counts + 2*base)/(marginal[:, :, None]+2)
    personal = conditional.round(13).argmax(axis=2)
    blind = (.995*pool + .005*prior/64)[MAP].sum(axis=0)
    blind = (blind/blind.sum(axis=1, keepdims=True)).round(13).argmax(axis=1)
    for i, history in enumerate(histories):
        for j, g in enumerate(ORDERS):
            weights, seen = selector(marginal, history[:, g])
            u, r = np.unravel_index(weights.round(13).argmax(), weights.shape)
            joint = np.zeros_like(pool)
            for person, rotation in zip(*np.nonzero(weights)):
                freq = marginal[person]+seen[rotation]+.25
                z = MAP[rotation]
                joint += weights[person, rotation]*freq[z, None]/freq.sum()*conditional[person, z]
            canon = np.argsort(MAP[j])
            expected = dict(vote=vote[u, MAP[r]], hard=hard[u, MAP[r]],
                            pooled=base[MAP[r]].round(13).argmax(axis=1),
                            personal=personal[u, MAP[r]], mixture=joint.round(13).argmax(axis=1),
                            blind=blind, true_vote=vote[i, canon], true_personal=personal[i, canon])
            for method, table in expected.items():
                np.testing.assert_array_equal(table, pred[i, j, METHODS.index(method)],
                                              err_msg=f"Reconstruction {method} person {i} assignment {j}")


def score(d, p, classes):
    pred = p["pred"]
    m = len(d["people"])
    require(pred.shape == (m, 6, len(METHODS), 64) and pred.dtype.kind in "iu" and
            0 <= pred.min() <= pred.max() < classes, "Invalid prediction arrays")
    counts, hard, vote = fit_tables(d, p, classes)
    rederive(counts, hard, vote, d["h"], pred)
    histories, person, left = set(), [], 0
    for i, n in enumerate(map(int, d["sizes"])):
        good = np.zeros(len(METHODS), dtype=np.int64)
        for j, g in enumerate(ORDERS):
            histories.add(tuple(sorted(map(tuple, d["h"][i][:, g]))))
            for z, label in zip(d["q"][left:left+n], d["truth"][left:left+n], strict=True):
                x = 16*int(z[g[0]]) + 4*int(z[g[1]]) + int(z[g[2]])
                good += pred[i, j, :, x] == label
        left += n
        person.append({method: F(int(hits), 6*n) for method, hits in zip(METHODS, good, strict=True)})
    scores = {k: sum(row[k] for row in person)/m for k in METHODS}
    scores.update(bounds(*masses(d["q"], d["truth"], d["sizes"], classes)))
    require(max(scores[k] for k in ("hard", "pooled", "blind")) <= scores["B1"] and
            max(scores.values()) == scores[f"B{m}"], "Invalid comparison to capacity")
    doc = dict(people=d["people"].tolist(), n=left, enroll=len(d["y"]),
               sizes=d["sizes"].tolist(), unique=len(histories), routes=p["routes"].tolist(),
               fit=p["fit"].tolist(), exact={k:str(v) for k,v in scores.items()},
               per_person=[{k:str(v) for k,v in a.items()} for a in person])
    return doc, scores


def audit(out=OUT, sources=False):
    lock = json.loads((out/"lock.json").read_bytes())
    packets = {"lock": digest(out/"lock.json")}
    keys = [f"{s}_{j}" for s in SOURCES for j in (0, 1)]
    packets.update({k:digest(out/f"{k}.npz") for k in keys})
    require(packets == json.loads((out/"packets.json").read_bytes()), "Packet manifest mismatch")
    predictions = {"packets": digest(out/"packets.json")}
    predictions.update({k:digest(out/f"{k}_pred.npz") for k in keys})
    require(predictions == json.loads((out/"predictions.json").read_bytes()), "Prediction manifest mismatch")
    doc = dict(predictions=digest(out/"predictions.json"), mean={})
    saved = json.loads((out/"scores.json").read_bytes())
    for source in SOURCES:
        folds, seen = [], set()
        for j in (0, 1):
            key = f"{source}_{j}"
            d = read_npz(out/f"{key}.npz")
            p = read_npz(out/f"{key}_pred.npz")
            ids = verify_ids(d, source, j)
            require(seen.isdisjoint(ids), f"Fold overlap in {source}")
            seen.update(ids)
            if source == "shift":
                check_reuse(read_npz(out/f"ideal_{j}.npz"), d)
            if sources:
                check_source(d, source, j, out.parents[1], lock)
            doc[key], values = score(d, p, CLASSES[source])
            require(doc[key] == saved[key], f"{key} scores, groups or training mismatch")
            folds.append(values)
            print(f"{key} OK  histories {doc[key]['unique']}/{6*len(d['people'])}"
                  f"  vote-hard table disagreements {np.count_nonzero(p['pred'][:,:,0] != p['pred'][:,:,1])}")
        mean = {k:(folds[0][k]+folds[1][k])/2 for k in folds[0]}
        doc["mean"][source] = {k:str(v) for k,v in mean.items()}
        margin = mean["vote"] - mean["B1"]
        print(f"{source}  vote {float(mean['vote']*100):.4f}%  B1 {float(mean['B1']*100):.4f}%"
              f"  delta {float(margin*100):+.4f} pp  vote>B1 {margin > 0}")
    require(doc == saved, "Source averages or score manifest mismatch")
    print("All recorded scores and Bk bounds verified. Roster and forest predictions were scored as supplied.")
    return doc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", action="store_true", help="Also check source IDs and labels locally")
    audit(sources=parser.parse_args().sources)
