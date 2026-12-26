"""Reproduce the full, descriptive same-precision benchmark (all 4,633 rows).

python -m tools.verified_full_run --output .research/full-replay.json
Add --cpu N to pin this process, --repeats 0 to replay just the decisions.
Use tools.verified_full_table for validation, aggregation and LaTeX export.
"""
from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import platform
from time import perf_counter_ns, process_time_ns

import numpy as np
import psutil
import scipy
import sklearn
from sklearn.preprocessing import StandardScaler
import threadpoolctl

from crossing.affine_safe import BLOCK, LADDER, METHODS, VerifiedVoronoi
from crossing.flow import MixtureFlow
from tools.affine_score_comparison import CACHE, RATIO, ROOT, numerical_paths
from tools import flat_boundary_transfer as transfer


FILES = ("crossing/affine_safe.py", "crossing/affine_certificate.py",
         "crossing/affine_score_interval.py", "crossing/flow.py",
         "tools/affine_score_comparison.py", "tools/flat_boundary_transfer.py",
         "tools/verified_full_run.py", "pyproject.toml", "uv.lock")
EXPECTED = {"iris": 149, "letter": 3620, "har": 864}
BATCH = transfer.REFERENCE_BATCH_SIZE


def hashes():
    return {path: sha256((ROOT / path).read_bytes()).hexdigest() for path in FILES}


def digest(array):
    return sha256(np.ascontiguousarray(array, dtype="<f8").tobytes()).hexdigest()


def cases(cache):
    sources = {"iris": transfer.iris_cases(), "letter": transfer.letter_cases(cache),
               "har": transfer.har_cases(cache)}
    for name, folds in sources.items():
        count = 0
        for fold, (x, y, test, _, info) in enumerate(folds, 1):
            scaler = StandardScaler().fit(x)
            model = MixtureFlow.fit(scaler.transform(x), y, prototypes=1,
                                    bandwidth_ratio=RATIO, seed=transfer.SEED)
            queries = scaler.transform(test)
            count += len(queries)
            data = dict(source=name, fold=fold, metadata=info, queries=len(test),
                        dimension=test.shape[1], sites=len(model.centers), beta_hex=float(model.beta).hex(),
                        centers_sha256=digest(model.centers), queries_sha256=digest(queries))
            yield data, model, queries
        if count != EXPECTED[name]:
            raise RuntimeError(f"Unexpected {name} row count {count}")


def measure(method, model, queries, horizon):
    """Include both initializations in hybrid setup, even for an empty fallback."""
    cpu_start = process_time_ns()
    start = perf_counter_ns()
    engine = VerifiedVoronoi(model.centers, model.beta, method)
    ready = perf_counter_ns()
    output = [engine.classify(queries[i:i+BATCH], horizon) for i in range(0, len(queries), BATCH)]
    end = perf_counter_ns()
    cpu_end = process_time_ns()
    return output, dict(setup_ns=ready-start, query_ns=end-ready,
                        total_ns=end-start, process_ns=cpu_end-cpu_start)


def check(parts, numerical_initial, departure, terminal):
    def collect(field):
        return np.concatenate([getattr(part, field) for part in parts])

    labels = collect("initial")
    stable = collect("stable")
    loss = collect("switched")
    if (np.any(stable & loss) or np.any((labels < 0) & (stable | loss))
            or np.any((labels >= 0) & (labels != numerical_initial))
            or np.any(stable & departure) or np.any(loss & ~terminal)):
        raise ArithmeticError("Inconsistent certificate or disagreement with DOP853 checkpoints")
    return dict(strict_initial=int((labels >= 0).sum()), stable=int(stable.sum()),
                terminal_loss=int(loss.sum()), unresolved=int((~(loss | stable)).sum()),
                row_steps=sum(part.row_steps for part in parts),
                facet_failures=np.flatnonzero(collect("facet_failures")).tolist(),
                interval_failures=np.flatnonzero(collect("interval_failures")).tolist(),
                verdicts="".join(np.where(stable, "S", np.where(loss, "L", "?"))),
                initial=labels.tolist())


def benchmark(data, model, queries, repeats):
    start_label, sampled = numerical_paths(model, queries)
    data["horizons"] = []
    for i, t in enumerate(transfer.HORIZONS):
        stop = (i+1) * transfer.CHECKPOINTS_PER_INCREMENT
        departure = np.any(sampled[:stop] != start_label, axis=0)
        loss = sampled[stop-1] != start_label
        row = dict(horizon=t, sampled_departures=int(departure.sum()), sampled_losses=int(loss.sum()),
                   results={}, samples=[])
        for r in range(-1, repeats):
            rotation = max(r, 0) % len(METHODS)
            order = METHODS[rotation:] + METHODS[:rotation]
            measurements = {}
            for name in order:
                psutil.cpu_percent(percpu=True)
                parts, timing = measure(name, model, queries, t)
                load = psutil.cpu_percent(percpu=True)
                result = check(parts, start_label, departure, loss)
                if r == -1:
                    row["results"][name] = result
                elif result != row["results"][name]:
                    raise ArithmeticError("Warm and timed classifications differ")
                measurements[name] = {**timing, "cpu_load_percent": load}
            if r >= 0:
                row["samples"].append(dict(order=order, methods=measurements))
        facet, interval, hybrid = (row["results"][m]["verdicts"] for m in METHODS)
        for f, v, h in zip(facet, interval, hybrid, strict=True):
            if (f != "?" and v != "?" and f != v) or h != (v if f == "?" else f):
                raise ArithmeticError("Validated methods conflict or hybrid differs from their union")
        data["horizons"].append(row)
        elapsed = sum(d["total_ns"] for s in row["samples"] for d in s["methods"].values())
        print(data["source"], data["fold"], t, "unresolved", hybrid.count("?"),
              "timed seconds", round(elapsed / 1e9, 2), flush=True)
    return data


def run(args):
    if args.repeats < 0:
        raise ValueError("Nonnegative repetition count required")
    cpu = psutil.Process()
    if args.cpu is not None:
        cpu.cpu_affinity([args.cpu])
    if np.finfo(float).tiny * np.float64(0.5) == 0:
        raise RuntimeError("Gradual underflow required")
    code = hashes()
    clock = lambda: datetime.now(timezone.utc).isoformat()
    with threadpoolctl.threadpool_limits(limits=1):
        env = dict(os=platform.platform(), processor=platform.processor(), python=platform.python_version(),
                   numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
                   psutil=psutil.__version__, threadpoolctl=threadpoolctl.__version__,
                   libraries=[{k: row.get(k) for k in ("internal_api", "version", "num_threads")}
                              for row in threadpoolctl.threadpool_info()],
                   logical_cores=psutil.cpu_count(), physical_cores=psutil.cpu_count(logical=False),
                   affinity=cpu.cpu_affinity() if hasattr(cpu, "cpu_affinity") else None)
        protocol = dict(seed=transfer.SEED, beta_ratio=RATIO, rows=EXPECTED, batch=BATCH, block=BLOCK,
                        ladder=LADDER, methods=METHODS, horizons=transfer.HORIZONS,
                        numerical_checkpoints=transfer.CHECKPOINTS.tolist(),
                        input_hash="C-order little-endian binary64", verdicts="S stable, L loss, ? unresolved",
                        sampling="All rows from existing transfer folds, with no additional cap",
                        training="Per-fold standardization and one centroid per class fitted on training only",
                        timing="One full untimed pass, then cyclic method order within each fold and horizon. "
                               "Preparation starts from fitted sites. Query timing includes all 64-row batches. "
                               "Hybrid eagerly prepares both stages. Common fitting, reference, checks and IO excluded. "
                               "Process time covers preparation and queries. CPU load is sampled per logical core "
                               "across each call including this process. No claim of an otherwise idle machine.",
                        warmups=1, repeats=args.repeats)
        archive = dict(study="Full binary64 comparison on previously examined queries",
                       code_sha256=code, sources=transfer.SOURCES, protocol=protocol,
                       environment=env, started_utc=clock(), folds=[])
        for data, model, queries in cases(args.cache):
            archive["folds"].append(benchmark(data, model, queries, args.repeats))
        archive["finished_utc"] = clock()
    if code != hashes():
        raise RuntimeError("A source file changed during the benchmark")
    transfer.write_result(args.output, archive)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cpu", type=int, help="Optional logical processor for this process only")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
