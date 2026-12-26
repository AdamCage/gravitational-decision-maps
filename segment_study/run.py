"""Use python -m segment_study.run from the project root."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import scipy
import sklearn
from threadpoolctl import threadpool_limits

from .audit import ROOT, SPEC_PATH, digest, seeds, summarize
from .data import FAMILIES, PARAMS, simulate
from .model import predict


def sources():
    files = [SPEC_PATH, ROOT.parent / "uv.lock", *sorted(ROOT.glob("*.py"))]
    return {f.relative_to(ROOT.parent).as_posix(): sha256(f.read_bytes()).hexdigest() for f in files}


def batch(seed):
    rows = []
    with threadpool_limits(limits=1):
        for name in FAMILIES:
            core, test, y = simulate(name, seed)
            pred, edge, diag = predict(core, test, PARAMS, diagnostics=True)
            rows.append({"family": name, "seed": seed, "core": digest(core), "test": digest(test),
                         "y": y.tolist(), "predictions": {k: v.tolist() for k, v in pred.items()},
                         "edge": edge.tolist(), "diagnostics": diag})
    return rows


def encoded(value, readable=True):
    return (json.dumps(value, sort_keys=True, indent=2 if readable else None,
                       separators=None if readable else (",", ":"), allow_nan=False)+"\n").encode()


def execute(stage, output, workers):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a new empty directory to preserve previous runs")
    if workers not in (1, 2, 3):
        raise ValueError("Choose 1, 2 or 3 workers")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"
    output.mkdir(parents=True, exist_ok=True)
    source = sources()
    roster = seeds(stage)
    started = perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, block in enumerate(pool.map(batch, roster), 1):
            rows.extend(block)
            if i % 20 == 0:
                print(f"{i}/{len(roster)} completed", flush=True)
    elapsed = perf_counter()-started
    if sources() != source:
        raise ValueError("Study source changed during execution")
    raw = {"stage": stage, "protocol_sha256": source["segment_study/protocol.json"],
           "source_sha256": source, "rows": rows}
    metrics = summarize(raw)
    env = {"python": platform.python_version(), "platform": platform.platform(),
           "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
           "workers": workers, "blas_threads": 1, "elapsed_s": elapsed}
    for filename, data in {"raw.json.gz": gzip.compress(encoded(raw, False), mtime=0),
                           "summary.json": encoded(metrics), "environment.json": encoded(env)}.items():
        with (output/filename).open("xb") as f:
            f.write(data)
    print(stage, metrics["conditional_success"], metrics["stronger_claim"], f"{elapsed:.2f}s")


def verify(output):
    raw = json.loads(gzip.decompress((output / "raw.json.gz").read_bytes()))
    if raw["source_sha256"] != sources():
        raise ValueError("Source mismatch")
    metrics = summarize(raw)
    if json.loads((output / "summary.json").read_bytes()) != metrics:
        raise ValueError("Archived summary differs from individual outcomes")
    print("Verified", raw["stage"], len(raw["rows"]), "worlds",
          metrics["conditional_success"], metrics["stronger_claim"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("development", "evaluation", "verify"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.stage == "verify":
        verify(args.output)
    else:
        execute(args.stage, args.output, args.workers)
