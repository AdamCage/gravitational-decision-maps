"""Post-registration implementation check. No fitting, tuning or new predictions.

Tabulate BA and paired intervals from the archived answers. Compare posterior
matrix entries with direct enumeration from regenerated calibration inputs.
"""

from collections import Counter
import gzip
import itertools
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
from segment_study.data import simulate


def audit():
    raw = json.loads(gzip.decompress((ROOT / "results/raw.json.gz").read_bytes()))
    report = json.loads((ROOT / "results/summary.json").read_bytes())
    assignments = np.asarray(list(itertools.permutations(range(8))))
    cols = np.arange(8)
    tasks = {}
    seen = set()
    max_error = 0.
    masks = Counter()
    methods = tuple(raw["rows"][0]["predictions"])
    for r in raw["rows"]:
        seed, family = r["seed"], r["family"]
        if r["core"] not in seen:
            data, _, _ = simulate(family, seed)
            # Design has sum(t²)=1, h=2 and unit observation variance.
            logits = 2*np.sum(data[:, :, 0, None]*data[:, :, 1:], axis=1)
            log_probability = logits[cols, assignments].sum(axis=1)
            p = np.exp(log_probability-log_probability.max())
            p /= p.sum()
            edge = np.stack([np.bincount(j, weights=p) for j in assignments.T])
            max_error = max(max_error, float(np.max(np.abs(edge-r["edge"]))))
            seen.add(r["core"])
        y = np.asarray(r["y"])
        predictions = np.asarray([r["predictions"][k] for k in methods])
        correct = predictions == y
        by_class = np.stack([correct[:, y == k].mean(axis=1) for k in cols])
        tasks[family, seed] = 100*by_class.mean(axis=0)
        p = r["predictions"]
        for key in ("coarse", "tight"):
            cert = r["diagnostics"][key]
            masks[key] += sum(cert)
            masks[key+"_failures"] += sum(ok and full != one for ok, full, one in
                                          zip(cert, p["joint"], p["max_mixture"], strict=True))
    if max_error > 1e-10 or masks["coarse_failures"] or masks["tight_failures"]:
        raise ArithmeticError("Posterior or certificate check failed")
    idx = np.random.default_rng(74511).integers(200, size=(10000, 200))
    checks = 0
    for scenario, table in {"positive": report["positive"], **report["families"]}.items():
        names = ("assigned", "perturbed") if scenario == "positive" else (scenario,)
        ba = np.stack([np.mean([tasks[name, seed] for name in names], axis=0)
                       for seed in range(251001, 251201)])
        for j, name in enumerate(methods):
            if abs(ba[:, j].mean()-table["ba_percent"][name]) > 1e-10:
                raise ArithmeticError("Class-balanced accuracy mismatch")
            if name == "joint":
                continue
            effect = ba[:, methods.index("joint")]-ba[:, j]
            ci = np.percentile(effect[idx].mean(axis=1), [2.5, 97.5])
            observed = table["contrasts"][name]
            if (abs(effect.mean()-observed["delta_pp"]) > 1e-10 or
                    np.max(np.abs(ci-observed["interval_95_pp"])) > 1e-10):
                raise ArithmeticError("Paired effect mismatch")
            checks += 1
    return {"worlds": len(tasks), "methods": len(methods), "intervals": checks,
            "unique_calibration_matrices": len(seen), "permutations_each": len(assignments),
            "max_abs_marginal_error": max_error, "certificates": dict(masks)}


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
