"""Audit and summarize archived labels without running any classifier."""

from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

from .data import FAMILIES, PARAMS, simulate


ROOT = Path(__file__).resolve().parent
SPEC_PATH = ROOT / "protocol.json"
SPEC = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
DESIGN = SPEC["evaluation"]
PRIMARY = SPEC["methods"]["candidate"]
REFERENCE = SPEC["methods"]["primary_control"]
METHODS = (
    "joint", "mean_joint", "map_joint", "independent", "mean_independent", "max_mixture",
    "sinkhorn", "sinkhorn_sharp", "sinkhorn_soft", "one_shared", "centroid",
    "class_ols", "pooled_ols", "partial_pool", "diag_predictive", "full_predictive",
    "independent_channels", "lda", "qda", "lda2", "svm", "logistic", "knn", "forest",
    *("pca_%s%s%s" % key for key in product(range(2), repeat=3)),
    *("mix_%s%s" % key for key in product(range(2), repeat=2)),
)


def seeds(stage):
    if stage == "development":
        return range(1010, 1034)
    if stage != "evaluation":
        raise ValueError(f"Unknown stage {stage}")
    start = DESIGN["seed_start"]
    return range(start, start + DESIGN["blocks"])


def digest(array):
    return sha256(np.ascontiguousarray(array, dtype="<f8").tobytes()).hexdigest()


def verify(raw):
    if raw["protocol_sha256"] != sha256(SPEC_PATH.read_bytes()).hexdigest():
        raise ValueError("Wrong protocol digest")
    if PARAMS != DESIGN["parameters"] or list(FAMILIES) != DESIGN["positive"]+DESIGN["negative"]:
        raise ValueError("Incorrect parameters or roster")
    roster = list(product(seeds(raw["stage"]), FAMILIES))
    if [(r["seed"], r["family"]) for r in raw["rows"]] != roster:
        raise ValueError("Wrong set or order of experimental units")
    k = PARAMS["classes"]
    labels = set(range(k))
    for r in raw["rows"]:
        core, x, y = simulate(r["family"], r["seed"])
        if digest(core) != r["core"] or digest(x) != r["test"] or y.tolist() != r["y"]:
            raise ValueError("Regenerated data mismatch")
        if Counter(r["y"]) != {i: PARAMS["test_per_class"] for i in labels}:
            raise ValueError("Unbalanced test data")
        edge = np.asarray(r["edge"])
        if (edge.shape != (k, k) or np.any(edge < 0) or not np.isfinite(edge).all() or
                any(np.max(np.abs(edge.sum(axis=axis)-1)) > 1e-10 for axis in (0, 1))):
            raise ValueError("Invalid posterior edge probabilities")
        if r["family"] == "assigned":
            base = r
        if r["family"] in ("reverse", "saturation") and (
                r["core"] != base["core"] or r["edge"] != base["edge"] or r["y"] != base["y"]):
            raise ValueError("Matched control has different inputs")
        p, d = r["predictions"], r["diagnostics"]
        if set(p) != set(METHODS) or any(len(a) != len(y) or not set(a) <= labels for a in p.values()):
            raise ValueError("Invalid prediction roster")
        if not -1e-12 <= d["model_conditional_gain"] <= 1:
            raise ValueError("Invalid conditional gain")
        coarse, tight = (np.asarray(d[t]) for t in ("coarse", "tight"))
        mismatch = np.array(p["max_mixture"]) != np.array(p[PRIMARY])
        if any(c.shape != y.shape or c.dtype != bool for c in (coarse, tight)):
            raise ValueError("Invalid certificate masks")
        if np.any((coarse & ~tight) | (tight & mismatch)):
            raise ValueError("Certificate contradiction")


def _table(rows, draws):
    n = draws.shape[1]
    y = np.array([r["y"] for r in rows])
    predictions = {k: np.array([r["predictions"][k] for r in rows]) for k in METHODS}
    # Within-world counts are exactly balanced and all worlds have equal weight.
    ba = {k: 100*float((p == y).mean()) for k, p in predictions.items()}
    d = [r["diagnostics"] for r in rows]
    result = {
        "worlds": len(rows), "blocks": n, "queries": int(y.size), "ba_percent": ba,
        "conditional_gain_pp_under_nominal_model": 100*float(np.mean([x["model_conditional_gain"] for x in d])),
        "coarse_coverage_percent": 100*float(np.mean([x["coarse"] for x in d])),
        "tight_coverage_percent": 100*float(np.mean([x["tight"] for x in d])),
        "contrasts": {},
    }
    main = predictions[PRIMARY]
    for k, p in predictions.items():
        if k == PRIMARY:
            continue
        changed = main != p
        gain, loss = changed & (main == y), changed & (p == y)
        values = 100*(gain.astype(float)-loss.astype(float)).reshape(n, -1).mean(axis=1)
        result["contrasts"][k] = {
            "delta_pp": float(values.mean()),
            "interval_95_pp": np.quantile(values[draws].mean(axis=1), [.025, .975]).tolist(),
            "changed": int(changed.sum()), "gained": int(gain.sum()), "lost": int(loss.sum()),
            "wrong_to_wrong": int((changed & ~gain & ~loss).sum()),
            "blocks_won": int((values > 0).sum()), "blocks_lost": int((values < 0).sum()),
        }
    return result


def summarize(raw):
    verify(raw)
    n = len(seeds(raw["stage"]))
    idx = np.random.default_rng(74511).integers(n, size=(10000, n))
    positive = DESIGN["positive"]
    pooled = _table([r for r in raw["rows"] if r["family"] in positive], idx)
    per_family = {f: _table([r for r in raw["rows"] if r["family"] == f], idx) for f in FAMILIES}
    criteria = {k: (v["delta_pp"] >= 2.0 and v["interval_95_pp"][0] > 0 and
                    all(per_family[f]["contrasts"][k]["delta_pp"] > 0 for f in positive))
                for k, v in pooled["contrasts"].items()}
    final = raw["stage"] == "evaluation"
    return {
        "stage": raw["stage"], "protocol_sha256": raw["protocol_sha256"], "hard_checks": "passed",
        "conditional_success": criteria[REFERENCE] if final else None,
        "stronger_claim": all(criteria.values()) if final else None,
        "criteria": criteria, "positive": pooled, "families": per_family,
    }
