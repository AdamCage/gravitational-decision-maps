"""Independent tabulation from saved individual answers. No training or inference."""

import gzip
import json
from pathlib import Path
from statistics import mean

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def _ba(row, method):
    packed = list(zip(row["y"], row["predictions"][method], strict=True))
    return 100*mean(mean(label == guess for label, guess in packed if label == c) for c in (0, 1))


def compute():
    summary = json.loads((ROOT / "results/summary.json").read_bytes())
    with gzip.open(ROOT / "results/raw.json.gz", "rt", encoding="utf-8") as handle:
        rows = json.load(handle)["rows"]
    indexed = {(r["family"], r["seed"]): r for r in rows}
    if len(indexed) != len(rows) or len(indexed) != 800:
        raise ValueError("Invalid evaluation roster")
    methods = tuple(rows[0]["predictions"])
    ba = {k: {m: _ba(r, m) for m in methods} for k, r in indexed.items()}
    seeds = list(range(140001, 140101))
    idx = np.random.default_rng(565281).integers(len(seeds), size=(10000, len(seeds)))
    output = {"status": "exploratory secondary contrasts after primary evaluation",
              "candidate": "gated_affine", "units": "percentage points", "by_condition": {}}
    tables = {"positive": summary["positive"], **summary["families"]}
    for condition, reported in tables.items():
        families = ("parallel", "slow_bend") if condition == "positive" else (condition,)
        values = {m: np.array([mean(ba[f, s][m] for f in families) for s in seeds]) for m in methods}
        for method, v in values.items():
            if abs(v.mean()-reported["ba_percent"][method]) > 1e-10:
                raise ValueError("Per-class BA does not reproduce summary")
            if method == "gated_four":
                continue
            recorded = reported["primary_minus_control"][method]
            diff = values["gated_four"] - v
            interval = np.quantile(diff[idx].mean(axis=1), [.025, .975])
            if (abs(diff.mean()-recorded["delta_pp"]) > 1e-10 or
                    np.max(np.abs(interval-recorded["interval_95_pp"])) > 1e-10):
                raise ValueError("Primary contrast mismatch")
        extra = {}
        for ref in ("cv_champion", "local_affine", "gated_four", "gated_zero"):
            diff = values["gated_affine"] - values[ref]
            extra[ref] = {
                "delta_pp": float(diff.mean()),
                "seed_interval_95_pp": np.quantile(diff[idx].mean(axis=1), [.025, .975]).tolist(),
                "wins": int((diff > 1e-10).sum()), "losses": int((diff < -1e-10).sum()),
            }
        output["by_condition"][condition] = extra
    return output


if __name__ == "__main__":
    print(json.dumps(compute(), ensure_ascii=False, indent=2, allow_nan=False))
