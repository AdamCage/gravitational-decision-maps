"""One row per published condition, with a separate flag for primary outcomes."""
import argparse
import csv
import io
import json
from pathlib import Path

BASE = Path(__file__).parent
TARGET = BASE / "summary.csv"


def records():
    panels = {}
    for path in sorted((BASE / "results").glob("*.json")):
        if path.name == "external_source.json":
            continue
        r = json.loads(path.read_bytes())
        if path.stem != r["tag"]:
            raise ValueError(f"Incorrect tag in {path}")
        panels[r["tag"]] = r
    if len(panels) != 41:
        raise ValueError("Incomplete result roster")
    return panels


def summarise(r):
    a, d = r["accuracy"], r["design"]
    role = dict(archive="retrospective", fresh="direct", sim="stress")[r["kind"]]
    if r["condition"] == "multiple":
        role = "primary"
    row = dict(tag=r["tag"], role=role, source=r["source"], rows=d["rows"],
               fits=d["replicates"], block_size=d["rows_per_block"])
    for key in ("clean", "raw", "profile", "selected", "context_boost", "adaptive",
                "axes_model", "no_context", "ungated", "regression"):
        row[key + "_pct"] = 100 * a[key]
    for key in ("selected", "context_boost", "raw", "profile"):
        c = r["contrasts"][key]
        row[key + "_delta_pp"] = c["delta_pp"]
        for prefix, field in (("ci95", "ci95_pp"), ("double_block_ci95", "paired2_ci95_pp")):
            for side, value in zip(("low", "high"), c[field], strict=True):
                row[f"{key}_{prefix}_{side}_pp"] = value
    c = r["contrasts"]["selected"]
    row.update(wins=c["wins"], losses=c["losses"], changed=c["changed"],
               wrong_to_wrong=c["wrong_to_wrong"], abstain_pct=100*r["abstain_rate"],
               clean_loss_pp=r["clean_loss_pp"], adaptive_bytes=r["max_adaptive_bytes"],
               selected_per_fit="|".join(r["selected"]),
               primary_pass=r["passed"] if role in ("primary", "direct") else "")
    for key in ("raw", "profile", "adaptive", "regression"):
        for field in ("mae", "rmse", "multiple", "large"):
            row[f"{key}_{field}"] = r["errors"][key][field]
    return {k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in row.items()}


def render():
    rows = [summarise(r) for r in records().values()]
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def verify():
    if TARGET.read_text(encoding="utf-8") != render():
        raise ValueError("The CSV differs from the published results")
    return 41


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    if cli.parse_args().write:
        TARGET.write_text(render(), encoding="utf-8", newline="\n")
    print("Verified CSV rows", verify())
