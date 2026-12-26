"""Recompute all decision quantities from the archived individual predictions."""

from collections import Counter
from hashlib import sha256

import numpy as np

from .data import FAMILIES, GEN, PROTOCOL_PATH, SHARED, SPEC, digest, make_world, seeds
from .model import CONTROLS, METHODS, PRIMARY, STATIC


def _validate(raw, *, inputs):
    if raw["protocol_sha256"] != sha256(PROTOCOL_PATH.read_bytes()).hexdigest():
        raise ValueError("Different scientific specification")
    roster = [(s, f) for s in seeds(raw["stage"]) for f in FAMILIES]
    if [(r["seed"], r["family"]) for r in raw["rows"]] != roster:
        raise ValueError("Unexpected seed-family roster")
    first = {}
    n = 4*GEN["test_rows_per_track"]
    for row in raw["rows"]:
        seed, family = row["seed"], row["family"]
        if inputs:
            world = make_world(family, seed)
            if (world.core.fingerprint() != row["train_sha256"] or digest(world.query) != row["query_sha256"]
                    or world.truth.tolist() != row["y"]):
                raise ValueError("Data digest or label mismatch")
        if Counter(row["y"]) != {0: n//2, 1: n//2}:
            raise ValueError("Each test batch must have equal class counts")
        pred, d = row["predictions"], row["diagnostics"]
        if set(pred) != set(METHODS) or any(
                len(p) != n or not set(p) <= {0, 1} for p in pred.values()):
            raise ValueError("Invalid prediction roster")
        if set(d["cv_scores"]) != set(STATIC) | {"four"} or not all(
                0 <= v <= 1 for v in d["cv_scores"].values()):
            raise ValueError("Invalid CV diagnostics")
        best = max(STATIC, key=d["cv_scores"].get)
        if d["champion"] != best or pred["cv_champion"] != pred[best]:
            raise ValueError("Wrong validation champion")
        gate = d["support"] >= .75 and d["cv_scores"]["four"] >= .80
        if (d["gate"] != gate or
                (gate and (pred[PRIMARY] != pred["ungated_four"] or pred["gated_zero"] != pred["center"])) or
                (not gate and any(pred[k] != pred[best] for k in pred if k.startswith("gated_")))):
            raise ValueError("Fallback rule violated")
        if family == "parallel":
            first[seed] = row
        if family in SHARED:
            base = first[seed]
            if (base["train_sha256"] != row["train_sha256"] or base["diagnostics"] != d):
                raise ValueError("Training data or fitted diagnostics changed for matched worlds")
        if family == "permuted":
            if (base["query_sha256"] != row["query_sha256"] or pred != base["predictions"]
                    or row["y"] != [1-y for y in base["y"]]):
                raise ValueError("Paired worlds changed inputs or predictions")
            for name in METHODS:
                total = sum(v == y for r in (base, row) for v, y in zip(r["predictions"][name], r["y"], strict=True))
                if total != n:
                    raise ValueError("Complementary balanced accuracies do not sum to one")
        if family == "invariant" and any(pred[k] != pred["center"] for k in
                                          ("gated_one", PRIMARY, "gated_exact", "gated_affine", "ungated_four")):
            raise ValueError("Change under the invariant construction")


def _summary(rows, draws):
    blocks, count = draws.shape[1], len(rows)
    if count % blocks:
        raise ValueError("Incomplete paired blocks")
    target = np.stack([r["y"] for r in rows])
    answers = {k: np.stack([r["predictions"][k] for r in rows]) for k in METHODS}
    n = target.size
    diag = [r["diagnostics"] for r in rows]
    # Equal class totals within each unit and equal unit size were checked above.
    # Arithmetic mean over all paired rows thus equals protocol macro BA.
    correct = {k: v == target for k, v in answers.items()}
    ba = {k: 100*float(p.mean()) for k, p in correct.items()}
    contrasts = {}
    for k in METHODS:
        if k == PRIMARY:
            continue
        change = answers[PRIMARY] != answers[k]
        gained = change & correct[PRIMARY]
        lost = change & correct[k]
        diff = 100*(gained.astype(float) - lost.astype(float)).reshape(blocks, -1).mean(axis=1)
        ci = np.quantile(diff[draws].mean(axis=1), [.025, .975])
        contrasts[k] = {
            "delta_pp": float(diff.mean()),
            "interval_95_pp": ci.tolist(),
            "updates": int(change.sum()),
            "gains": int(gained.sum()),
            "losses": int(lost.sum()),
            "wrong_to_wrong": int((change & ~gained & ~lost).sum()),
            "oracle_gain_ceiling_pp": 100*float(gained.mean()),
            "blocks_won": int((diff > 0).sum()),
            "blocks_lost": int((diff < 0).sum()),
        }
    return {
        "worlds": count, "queries": n, "ba_percent": ba,
        "primary_minus_control": contrasts,
        "gate_open": sum(d["gate"] for d in diag),
        "champion_counts": dict(Counter(d["champion"] for d in diag)),
        "mean_support": float(np.mean([d["support"] for d in diag])),
        "mean_cv_four_percent": 100*float(np.mean([d["cv_scores"]["four"] for d in diag])),
        "median_fragment_ratio_per_world": float(np.median([d["median_eigenvalue_ratio"] for d in diag])),
        "median_worst_sine_per_world": float(np.median([d["median_worst_sine"] for d in diag])),
    }


def summarize(raw, *, inputs=False):
    _validate(raw, inputs=inputs)
    size = len(seeds(raw["stage"]))
    draws = np.random.default_rng(565281).integers(size, size=(10000, size))
    families = {f: _summary([r for r in raw["rows"] if r["family"] == f], draws) for f in FAMILIES}
    positive = GEN["positive"]
    pooled = _summary([r for r in raw["rows"] if r["family"] in positive], draws)
    contrasts = pooled["primary_minus_control"]
    threshold = SPEC["analysis"]["practical_gain_pp"]
    criteria = {name: contrasts[name]["delta_pp"] >= threshold and contrasts[name]["interval_95_pp"][0] > 0
                for name in CONTROLS}
    criteria["per_family_positive"] = all(
        families[f]["primary_minus_control"]["cv_champion"]["delta_pp"] > 0 for f in positive)
    return {
        "stage": raw["stage"], "protocol_sha256": raw["protocol_sha256"],
        "positive": pooled, "families": families, "hard_checks": "passed",
        "criteria": criteria, "go": all(criteria.values()) if raw["stage"] == "evaluation" else None,
    }
