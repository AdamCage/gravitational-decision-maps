"""Run from the root with python -m tangent_study.run. Never overwrite evidence."""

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

from .audit import summarize
from .data import FAMILIES, PROTOCOL_PATH, ROOT, digest, make_world, seeds
from .model import Trained


def _source():
    files = [PROTOCOL_PATH, ROOT.parent / "uv.lock", *sorted(ROOT.glob("*.py"))]
    return {f.relative_to(ROOT.parent).as_posix(): sha256(f.read_bytes()).hexdigest() for f in files}


def _worlds(seed):
    rows = []
    cache = {}
    with threadpool_limits(limits=1):
        for family in FAMILIES:
            world = make_world(family, seed)
            train_hash = world.core.fingerprint()
            if train_hash not in cache:
                cache[train_hash] = Trained.fit(world.core)
            trained = cache[train_hash]
            predictions = trained.predict(world.query)
            rows.append({"family": family, "seed": seed, "train_sha256": train_hash,
                         "query_sha256": digest(world.query), "diagnostics": trained.diagnostics(),
                         "predictions": {k: v.tolist() for k, v in predictions.items()},
                         "y": world.truth.tolist()})
    return rows


def _timings():
    # A development diagnostic, not part of method selection or the decision rule.
    case = make_world("slow_bend", seeds("development")[0])
    reps = 30
    with threadpool_limits(limits=1):
        trained = Trained.fit(case.core)
        tasks = {
            "all_predictions": lambda: trained.predict(case.query),
            "geometry_all": lambda: trained.geometry.predict(case.query),
            "geometry_without_exact": lambda: trained.geometry.predict(case.query, full=False),
            "svm": lambda: trained.controls["svm"].predict(case.query),
        }
        elapsed = {key: [] for key in tasks}
        for f in tasks.values():
            f()
        rng = np.random.default_rng(42)
        for _ in range(reps):
            for key in rng.permutation(list(tasks)):
                start = perf_counter()
                tasks[key]()
                elapsed[key].append((perf_counter()-start)*1000)
    return {"n": len(case.query), "repeats": reps, "seed": 11, "family": "slow_bend",
            "batch_ms_median_p95": {k: np.quantile(v, [.5, .95]).tolist() for k, v in elapsed.items()}}


def _json(obj, *, pretty=False):
    return (json.dumps(obj, indent=2 if pretty else None, sort_keys=True,
                       allow_nan=False, separators=None if pretty else (",", ":")) + "\n").encode()


def execute(stage, output, workers):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a new empty directory to preserve previous runs")
    if workers not in (1, 2, 3):
        raise ValueError("One to three processes required")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"
    output.mkdir(parents=True, exist_ok=True)
    source = _source()
    roster = seeds(stage)
    started = perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, batch in enumerate(pool.map(_worlds, roster), start=1):
            rows.extend(batch)
            if i % 10 == 0:
                print(f"{i}/{len(roster)} seed blocks completed", flush=True)
    elapsed = perf_counter() - started
    if _source() != source:
        raise ValueError("Scientific source changed during execution")
    raw = {"stage": stage, "protocol_sha256": source["tangent_study/protocol.json"],
           "source_sha256": source, "rows": rows}
    metrics = summarize(raw, inputs=True)
    environment = {"python": platform.python_version(), "platform": platform.platform(),
                   "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
                   "workers": workers, "blas_threads": 1, "elapsed_s": elapsed, "development_timing": _timings()}
    for name, data in {"raw.json.gz": gzip.compress(_json(raw), mtime=0),
                       "summary.json": _json(metrics, pretty=True),
                       "environment.json": _json(environment, pretty=True)}.items():
        with (output/name).open("xb") as f:
            f.write(data)
    print(stage, metrics["criteria"], f"{elapsed:.2f}s")


def verify(output):
    raw = json.loads(gzip.decompress((output / "raw.json.gz").read_bytes()))
    if raw["source_sha256"] != _source():
        raise ValueError("Source files differ from recorded run")
    metrics = summarize(raw, inputs=True)
    if json.loads((output / "summary.json").read_bytes()) != metrics:
        raise ValueError("Archived summary differs from per-query audit")
    print("Verified", raw["stage"], len(raw["rows"]), "worlds", metrics["criteria"])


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
