"""Replay the exact noninvariance witnesses in the SIMODS article.

The classifier and the driving field use the same equal-mass sites. Distances
and projection comparisons are rational after fitting. No numerical root
finder, sampled trajectory or test label is used for the conclusion.
"""
from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def sub(x, y):
    return tuple(a - b for a, b in zip(x, y, strict=True))


def norm2(x):
    return dot(x, x)


def closest_facet(rows):
    sites = tuple(tuple(Fraction(float(x)) for x in row) for row in rows)
    distance, i, j = min((norm2(sub(a, b)), i, j)
                         for i, a in enumerate(sites) for j, b in enumerate(sites) if i < j)
    if not distance:
        raise ValueError("Distinct sites required")
    n = sub(sites[i], sites[j])
    mid = tuple((a + b) / 2 for a, b in zip(sites[i], sites[j], strict=True))
    others = [k for k in range(len(sites)) if k not in (i, j)]
    if not all(4 * norm2(sub(sites[k], mid)) > distance for k in others):
        raise ArithmeticError("The chosen bisector lacks a strict midpoint witness")
    offsets = [dot(n, sub(a, mid)) for a in sites]
    projected = [sub(a, tuple(x * r / distance for x in n))
                 for a, r in zip(sites, offsets, strict=True)]
    counts = Counter(projected)
    singletons = [k for k in others if counts[projected[k]] == 1 and offsets[k] != 0]
    return {"nearest_pair": [i, j], "squared_distance": str(distance),
            "twice_sum_normal_offsets": str(2 * sum(offsets)),
            "off_plane_singleton_indices": singletons}


def replay():
    import numpy as np
    from threadpoolctl import threadpool_limits
    from tools import affine_score_comparison as study
    cases = {"iris": study.transfer.iris_cases(),
             "letter": study.transfer.letter_cases(study.CACHE),
             "har": study.transfer.har_cases(study.CACHE)}
    records = {}
    seen = set()
    with threadpool_limits(limits=1):
        for name, iterator in cases.items():
            for fold, model, _, _ in study.cases_with_model(iterator):
                sites = model.centers
                encoded = np.ascontiguousarray(sites, dtype="<f8").tobytes()
                seen.add((sites.shape, encoded))
                record = closest_facet(sites)
                record["centers_sha256"] = sha256(encoded).hexdigest()
                if (len(record["off_plane_singleton_indices"]) != len(sites)-2
                        or Fraction(record["twice_sum_normal_offsets"]) == 0):
                    raise ArithmeticError(f"Missing witness for {name} fold {fold}")
                records[f"{name}_{fold}"] = record
    return {"distinct_site_arrays": len(seen), "blocks": records}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare the witness and benchmark records")
    args = parser.parse_args()
    # Negative and positive controls, including a third point on the bisector.
    for control in [[[-1.], [1.]], [[-1., 0.], [1., 0.], [0., 4.]]]:
        if closest_facet(control)["off_plane_singleton_indices"]:
            raise ArithmeticError("Spurious witness for a reflection")
    if closest_facet([[-1., 0.], [1., 0.], [0.5, 4.]])["off_plane_singleton_indices"] != [2]:
        raise ArithmeticError("Missing off-plane singleton")
    result = replay()
    if args.check:
        saved = json.loads(Path(__file__).with_name("facet_witnesses.json").read_text(encoding="utf-8"))
        if saved != result:
            raise RuntimeError("The rational witness records differ from the fitted models")
        study = ROOT / "crossing_results" / "verified_full_run.json"
        folds = json.loads(study.read_text(encoding="utf-8"))["folds"]
        expected = {f"{f['source']}_{f['fold']}": f["centers_sha256"] for f in folds}
        observed = {k: v["centers_sha256"] for k, v in result["blocks"].items()}
        if observed != expected:
            raise RuntimeError("The global witnesses and the local benchmark use different centers")
        print(f"Matched {len(folds)} blocks and {result['distinct_site_arrays']} distinct site arrays.")
    else:
        print(json.dumps(result, indent=2))
