"""Verify the full raw archive and derive paired pass totals and a LaTeX table.

python -m tools.verified_full_table                   # write summary and table
python -m tools.verified_full_table --check           # read-only verification
python -m tools.verified_full_table --check --compare-replay .research/full-replay.json
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from tools.verified_full_run import (
    BATCH, BLOCK, EXPECTED, LADDER, METHODS, RATIO, ROOT, hashes, transfer,
)


RAW = ROOT / "crossing_results/verified_full_run.json"
SUMMARY = ROOT / "crossing_results/verified_full_summary.json"
TABLE = ROOT / "paper/verified_full_table.tex"
FIELDS = ("setup_ns", "query_ns", "total_ns", "process_ns")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verified_payload(archive):
    """Validate metadata, per-row consistency, timing order and raw count identities."""
    protocol = archive["protocol"]
    require(archive["code_sha256"] == hashes(), "Input code or environment lock changed")
    require(archive["sources"] == transfer.SOURCES, "Source metadata changed")
    require(protocol["rows"] == EXPECTED and protocol["batch"] == BATCH and protocol["block"] == BLOCK
            and protocol["beta_ratio"] == RATIO and protocol["seed"] == transfer.SEED
            and protocol["warmups"] == 1 and protocol["methods"] == list(METHODS)
            and protocol["horizons"] == list(transfer.HORIZONS) and protocol["ladder"] == list(LADDER)
            and protocol["numerical_checkpoints"] == transfer.CHECKPOINTS.tolist(), "Unexpected protocol")
    expected_order = [(source, i) for source in EXPECTED for i in range(1, transfer.FOLDS+1)]
    require([(f["source"], f["fold"]) for f in archive["folds"]] == expected_order, "Missing folds")
    actual = {name: 0 for name in EXPECTED}
    records = []
    for fold in archive["folds"]:
        n = fold["queries"]
        actual[fold["source"]] += n
        require([r["horizon"] for r in fold["horizons"]] == list(transfer.HORIZONS), "Wrong horizons")
        # Exclude timing and host-dependent diagnostics from the replay equality check.
        numerical = []
        for row in fold["horizons"]:
            require(0 <= row["sampled_losses"] <= row["sampled_departures"] <= n, "Invalid DOP853 count")
            for name in METHODS:
                result = row["results"][name]
                code = result["verdicts"]
                labels = result["initial"]
                require(len(labels) == len(code) == n and set(code) <= set("SL?"), "Invalid row states")
                require(all(-1 <= i < fold["sites"] and (i != -1 or v == "?")
                            for i, v in zip(labels, code, strict=True)), "Invalid initial classes")
                require(sum(i >= 0 for i in labels) == result["strict_initial"]
                        and code.count("S") == result["stable"]
                        and code.count("L") == result["terminal_loss"]
                        and code.count("?") == result["unresolved"], "Incorrect totals")
                require(result["terminal_loss"] <= row["sampled_losses"]
                        and result["stable"] <= n - row["sampled_departures"], "Inconsistent path check")
                for flag in ("facet_failures", "interval_failures"):
                    ids = result[flag]
                    require(sorted(set(ids)) == ids and all(0 <= i < n for i in ids), "Invalid failure rows")
            stages = [row["results"][m] for m in METHODS]
            for j in range(n):
                f, v, h = [method["verdicts"][j] for method in stages]
                initial = {method["initial"][j] for method in stages} - {-1}
                require(len(initial) <= 1, "Conflicting initial classes")
                require((f == "?" or v == "?" or f == v) and h == (v if f == "?" else f),
                        "Conflicting proof or wrong fallback")
            require(len(row["samples"]) == protocol["repeats"], "Missing timing repeat")
            for i, sample in enumerate(row["samples"]):
                r = i % len(METHODS)
                require(sample["order"] == list(METHODS[r:] + METHODS[:r]), "Order changed")
                for name in METHODS:
                    m = sample["methods"][name]
                    require(m["setup_ns"] + m["query_ns"] == m["total_ns"]
                            and all(m[x] >= 0 for x in FIELDS), "Inconsistent timing")
                    load = m["cpu_load_percent"]
                    require(len(load) == archive["environment"]["logical_cores"]
                            and all(0 <= x <= 100 for x in load), "Invalid CPU samples")
            numerical.append(row["results"])
        records.append({**{k: v for k, v in fold.items() if k != "horizons"}, "results": numerical})
    require(actual == EXPECTED, "Unexpected row counts")
    return records


def break_even(n, interval, hybrid):
    """Positive integer rows satisfying S_H + n*c_H < S_I + n*c_I.

    The measured mean cost per row assumes a fixed batch and source mix.
    Work in integer nanoseconds with a common denominator of n rows.
    """
    setup_cost = n * (hybrid["setup_ns"] - interval["setup_ns"])
    saving = interval["query_ns"] - hybrid["query_ns"]
    if saving > 0:
        return {"min_rows": max(1, setup_cost // saving + 1), "max_rows": None}
    if saving == 0:
        return {"min_rows": 1, "max_rows": None} if setup_cost < 0 else None
    last = (-setup_cost - 1) // (-saving)
    return {"min_rows": 1, "max_rows": last} if last >= 1 else None


def aggregate(archive, folds, index):
    rows = [fold["horizons"][index] for fold in folds]
    n = sum(fold["queries"] for fold in folds)
    repeats = archive["protocol"]["repeats"]
    require(repeats > 0 and repeats % 2 == 1, "Use an odd number of timing repeats to report totals")
    result = dict(horizon=rows[0]["horizon"], queries=n,
                  sampled_departures=sum(row["sampled_departures"] for row in rows),
                  sampled_losses=sum(row["sampled_losses"] for row in rows), methods={})
    for method in METHODS:
        raw = [r["results"][method] for r in rows]
        counts = {field: sum(r[field] for r in raw)
                  for field in ("strict_initial", "stable", "terminal_loss", "unresolved", "row_steps")}
        counts["decided"] = n - counts["unresolved"]
        for key in ("facet_failures", "interval_failures"):
            counts[key] = sum(len(r[key]) for r in raw)
        measurements = [[r["samples"][i]["methods"][method] for r in rows] for i in range(repeats)]
        totals = {field: [sum(r[field] for r in group) for group in measurements] for field in FIELDS}
        medians = {field: median(values) for field, values in totals.items()}
        all_calls = [call for repeat in measurements for call in repeat]
        elapsed = sum(totals["total_ns"])
        load = [round(sum(r["cpu_load_percent"][cpu] * r["total_ns"] for r in all_calls) / elapsed, 2)
                for cpu in range(archive["environment"]["logical_cores"])]
        result["methods"][method] = dict(**counts, median=medians, pass_totals=totals,
                                         weighted_load_percent=load,
                                         process_wall_ratio=round(sum(totals["process_ns"])/elapsed, 4))
    interval = result["methods"]["interval"]["median"]
    hybrid = result["methods"]["facet_then_interval"]["median"]
    result["hybrid_faster_at_rows"] = break_even(n, interval, hybrid)
    result["hybrid_faster_at_passes"] = break_even(1, interval, hybrid)
    result["interval_over_hybrid"] = {field: round(interval[field]/hybrid[field], 5)
                                      for field in ("query_ns", "total_ns")}
    return result


def summarize(archive):
    return {
        "aggregation": "Sum the matched repeat across folds, then take the median over repeats. "
                       "Total includes method setup on each fold. Setup and query medians are separate. "
                       "Host loads are weighted by wall time and include the measured process.",
        "break_even": "Descriptive linear projection using median setup and query timings, fixed mix of "
                      "sources and nine preparations for the pooled experiment. Pass counts cover complete "
                      "repetitions with one initial setup. Equivalent rows use a linear scaling. Strict inequality. "
                      "Null means no advantageous positive integer count, null max_rows means no upper cutoff. "
                      "Batch occupancy may change with workload. The thresholds are not measured latencies.",
        "scopes": {source: [aggregate(archive, [f for f in archive["folds"]
                                              if source == "all" or f["source"] == source], index)
                            for index in range(len(transfer.HORIZONS))] for source in (*EXPECTED, "all")},
    }


def latex(summary):
    lines = [r"\begin{tabular}{@{}rrrrrrrr@{}}", r"\toprule",
             r"$T$ & Facet & Interval & Hybrid & $I$ (ms) & $H$ (ms) & $I^+$ (ms) & $H^+$ (ms) \\",
             r"\midrule"]
    for row in summary["scopes"]["all"]:
        methods = row["methods"]
        counts = [str(methods[key]["decided"]) for key in METHODS]
        costs = [str(round(methods[key]["median"][field]/1e6))
                 for field in ("query_ns", "total_ns") for key in METHODS[1:]]
        lines.append(" & ".join([format(row["horizon"], ".2f"), *counts, *costs]) + r" \\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", ""])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--summary", type=Path, default=SUMMARY)
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--compare-replay", type=Path)
    args = parser.parse_args()
    archive = json.loads(args.raw.read_text(encoding="utf-8"))
    payload = verified_payload(archive)
    if args.compare_replay:
        replay = json.loads(args.compare_replay.read_text(encoding="utf-8"))
        require(payload == verified_payload(replay), "Replay differs from archived inputs or decisions")
    summary = summarize(archive)
    summary["raw_sha256"] = sha256(args.raw.read_bytes()).hexdigest()
    summary["aggregation_code_sha256"] = sha256(Path(__file__).read_bytes()).hexdigest()
    table = latex(summary)
    if args.check:
        require(json.loads(args.summary.read_text(encoding="utf-8")) == summary, "Summary mismatch")
        require(args.table.read_text(encoding="utf-8") == table, "LaTeX table mismatch")
    else:
        transfer.write_result(args.summary, summary)
        args.table.parent.mkdir(parents=True, exist_ok=True)
        args.table.write_text(table, encoding="utf-8", newline="\n")
    print(table)


if __name__ == "__main__":
    main()
