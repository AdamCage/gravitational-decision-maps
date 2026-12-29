"""Offline entry point placed at the root of simods-replication.zip."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_files(root):
    manifest = json.loads((root/"SHA256SUMS.json").read_bytes())
    for name in ("replay.py", "inputs.npz", "crossing_results/verified_full_run.json",
                 "paper/verified_full_table.tex"):
        require(name in manifest, "Missing manifest entry "+name)
    for name, digest in manifest.items():
        path = (root/name).resolve()
        require(path.is_relative_to(root) and path.is_file()
                and sha256(path.read_bytes()).hexdigest() == digest, "Missing or changed "+name)
    print("Matched", len(manifest), "file digests.", flush=True)


def same_numeric(actual, expected, path="root"):
    """Permit rounding variation only in the floating quadrature diagnostics."""
    if isinstance(expected, dict):
        require(actual.keys() == expected.keys(), "Fields differ in "+path)
        for k, v in expected.items():
            same_numeric(actual[k], v, path+"."+k)
    elif isinstance(expected, list):
        require(len(actual) == len(expected), "Lengths differ in "+path)
        for i, v in enumerate(expected):
            same_numeric(actual[i], v, path+f"[{i}]")
    elif isinstance(expected, float):
        require(math.isclose(actual, expected, rel_tol=1e-8, abs_tol=1e-10),
                f"Numerical mismatch in {path}: {actual} vs {expected}")
    else:
        require(actual == expected, "Metadata differs in "+path)


def quadrature():
    import numpy as np
    from tools.switching_mass_validation import run_validation, overlap_masses
    stored = json.loads((ROOT/"crossing_results/switching_mass_validation.json").read_bytes())
    same_numeric(run_validation(), stored)
    for t in (0.08, 0.005):
        change = sum(np.subtract(overlap_masses(j, t, 256), overlap_masses(j, t, 512))
                     for j in range(3)).tolist()
        if t == .08:
            require(format(abs(change[1]), ".3g") == "4.78e-06", "Check order-512 overlap value")
        print(f"Order 512 minus 256 at T={t}, lower and upper mass changes", change, flush=True)


def historical_subset(archive):
    old = json.loads((ROOT/"crossing_results/affine_score_comparison.json").read_bytes())
    require(old["sources"] == archive["sources"] and old["max_rows_per_fold"] == 96
            and all(archive["code_sha256"][k] == v for k, v in old["code_sha256"].items()),
            "Earlier comparison changed")
    count = 0
    for fold in archive["folds"]:
        item = old["results"][fold["source"]][fold["fold"]-1]
        k = min(96, fold["queries"])
        require(item["rows"] == k and item["fold"] == fold["fold"]
                and item["sample_indices"] == [j*fold["queries"]//k for j in range(k)],
                "Earlier sample indices changed")
        row = item["comparisons"][0]
        require(row["horizon"] == .15 and row["outcomes"]["facet_then_interval"]["unresolved"] == 0,
                "Earlier coverage differs")
        count += k
    require(count == 725, "Earlier denominator changed")


def workload_sensitivity(archive):
    from tools.verified_full_table import aggregate
    folds = [f for f in archive["folds"] if f["source"] != "letter"]
    require(len(folds) == 6 and sum(f["queries"] for f in folds) == 1013, "Subset changed")
    for i, expected in enumerate(((2.78, 1, 0), (2.09, 7, 5), (1.01, 41, 40))):
        row = aggregate(archive, folds, i)
        m = row["methods"]
        ratio = m["interval"]["median"]["total_ns"]/m["facet_then_interval"]["median"]["total_ns"]
        observed = round(ratio, 2), m["interval"]["unresolved"], m["facet_then_interval"]["unresolved"]
        require(observed == expected, "Workload sensitivity differs")
        print("Without Letter at T", row["horizon"], "I/H and unresolved (I, H)", observed)
    shares = []
    for r in range(archive["protocol"]["repeats"]):
        def cost(f):
            return f["horizons"][0]["samples"][r]["methods"]["interval"]["query_ns"]
        total = sum(map(cost, archive["folds"]))
        shares.append(100*(total-sum(map(cost, folds)))/total)
    require((round(min(shares), 1), round(max(shares), 1)) == (92.6, 92.7),
            "Letter query-time share differs")


def replay(archive, full):
    import numpy as np
    from crossing.flow import MixtureFlow
    from paper.check_facet_witnesses import closest_facet
    from tools.verified_full_run import benchmark, digest
    from tools.verified_full_table import verified_payload, summarize
    verified_payload(archive)
    historical_subset(archive)
    workload_sensitivity(archive)
    witness = json.loads((ROOT/"paper/facet_witnesses.json").read_bytes())
    blocks = {}
    seen = set()
    with np.load(ROOT/"inputs.npz", allow_pickle=False) as arrays:
        require(len(arrays.files) == len(set(arrays.files)) == 2*len(archive["folds"]),
                "Unexpected input roster")
        for fold in archive["folds"]:
            key = f"{fold['source']}_{fold['fold']}"
            centers, queries = arrays[key+"_centers"], arrays[key+"_queries"]
            for name, data, size in (("centers", centers, "sites"), ("queries", queries, "queries")):
                require(data.shape == (fold[size], fold["dimension"]) and data.dtype.str == "<f8"
                        and digest(data) == fold[name+"_sha256"], "Input mismatch in "+key+" "+name)
            seen.add(digest(centers))
            blocks[key] = dict(closest_facet(centers), centers_sha256=digest(centers))
            if full:
                # The reference readout uses one equally weighted site per class.
                model = MixtureFlow(centers, np.arange(len(centers)), np.ones(len(centers)),
                                    float.fromhex(fold["beta_hex"]))
                record = benchmark({"source": fold["source"], "fold": fold["fold"]},
                                   model, queries, 0)
                for actual, expected in zip(record["horizons"], fold["horizons"], strict=True):
                    require(actual["horizon"] == expected["horizon"]
                            and actual["results"] == expected["results"],
                            f"Row-level replay differs at {key}, T={expected['horizon']}")
    require(dict(blocks=blocks, distinct_site_arrays=len(seen)) == witness, "Rational witnesses differ")
    print("Matched all 9 input blocks and all exact witnesses. Distinct geometries", len(seen))
    for row in summarize(archive)["scopes"]["all"]:
        m = row["methods"]
        h = m["facet_then_interval"]
        require(m["interval"]["terminal_loss"] == h["terminal_loss"],
                "Extra hybrid verdicts include a loss")
        print("T", row["horizon"], "label changes in",
              (h["terminal_loss"], h["terminal_loss"]+h["unresolved"]),
              "archived total time ratio I/H", row["interval_over_hybrid"]["total_ns"])
    if full:
        print("All 4,633 inputs, 3 horizons and 3 procedures reproduced.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Replay quadrature, DOP853 and certificates")
    parser.add_argument("--refit", type=Path, metavar="CACHE",
                        help="Also refit from checked UCI files, downloaded if absent")
    args = parser.parse_args()
    start = time.perf_counter()
    verify_files(ROOT)
    import numpy as np
    from threadpoolctl import threadpool_limits
    from tools.verified_full_run import cases
    require(np.finfo(float).tiny * np.float64(0.5) != 0, "Gradual underflow required")
    subprocess.run([sys.executable, "-E", "-s", "-B", "-m", "tools.verified_full_table", "--check"],
                   cwd=ROOT, check=True)
    raw = json.loads((ROOT/"crossing_results/verified_full_run.json").read_bytes())
    with threadpool_limits(limits=1):
        if args.refit:
            for (record, _, _), fold in zip(cases(args.refit), raw["folds"], strict=True):
                require(record == {k: v for k, v in fold.items() if k != "horizons"},
                        f"Different fitted encoding: {record['source']} {record['fold']}")
            print("Reconstructed all encoded inputs from verified source data.", flush=True)
        if args.full:
            quadrature()
        replay(raw, args.full)
    print("Elapsed seconds", round(time.perf_counter()-start, 2), flush=True)


if __name__ == "__main__":
    main()
