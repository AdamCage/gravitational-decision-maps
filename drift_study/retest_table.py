"""Readable, machine-verifiable stream summaries for the second study."""
import argparse
import csv
import io
import json
from pathlib import Path

from . import table

BASE = Path(__file__).parent
TARGET = BASE/"retest_summary.csv"


def records():
    panels = {}
    for panel in table.PANELS:
        for s in table.TASKS:
            if s == "external" and panel == "meter":
                continue
            tag = s+"_"+panel
            r = json.loads((BASE/"retest_results"/(tag+".json")).read_bytes())
            if (r["source"],r["panel"]) != (s,panel):
                raise ValueError(f"{tag} does not match the summary")
            panels[tag] = r
    return panels


def summarise(tag,r):
    row = dict(tag=tag,frames=r["frames"],windows=r["windows"],payload=r["payload"],
               clean_loss_pp=r["clean_loss_pp"],model_bytes=r["parameter_bytes"],
               pilot_table_bytes=r["reference_table_bytes"])
    for k in ("detection","fixed","selectors"):
        row[k+"_passed"] = r.get("passed",{}).get(k)
    row["specificity_passed"] = r.get("specificity_passed")
    for k in ("v2","switch","energy","v2_1","v2_2","v2_4"):
        d = r["detection"][k]
        for metric in ("sensitivity","false_alarm_rate","balanced_accuracy","within_two_rate",
                       "mean_delay","mean_return_delay"):
            row[k+"_"+metric] = d[metric]
        for field in ("tp","fp","tn","fn"):
            row[k+"_"+field] = d["confusion"][field]
    d = r["detection"]["v2"]
    row.update(episodes=d["episodes"],missed=d["missed"],transitions=d["transitions"]["true_changes"],
               exact_transitions=d["transitions"]["exact_changes"])
    for name in ("full","context","raw"):
        row[name+"_windows"] = r["policies"]["v2"]["modes"][name]
    for k,acc in r["accuracy"].items():
        row[k+"_pct"] = 100*acc
        row[k+"_mae"] = r["errors"][k]["mae"]
        row[k+"_rmse"] = r["errors"][k]["rmse"]
        row[k+"_correct_per_100_frames"] = 100*r["correct_per_transmission"][k]
    for k,c in r["contrasts"].items():
        row[k+"_delta_pp"] = c["delta_pp"]
        for field in ("ci95_pp","paired2_ci95_pp","fits_ci95_pp"):
            row[k+"_lower_"+field], row[k+"_upper_"+field] = c[field]
    return {k:(f"{v:.6f}" if isinstance(v,float) else v) for k,v in row.items()}


def render():
    rows = [summarise(k,r) for k,r in records().items()]
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def verify():
    if TARGET.read_text(encoding="utf-8") != render():
        raise ValueError("CSV differs from the retest results")
    return len(records())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write",action="store_true")
    if cli.parse_args().write:
        TARGET.write_text(render(),encoding="utf-8",newline="\n")
    print("Verified",verify(),"rows")
