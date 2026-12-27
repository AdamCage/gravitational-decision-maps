"""One summary row per stream, including the registered comparisons and harms."""
import argparse
import csv
import io
import json
from pathlib import Path

BASE = Path(__file__).parent
TARGET = BASE/"summary.csv"
TASKS = ("food","letters","external")
PANELS = ("main","partial","lag","null","clean","rate","meter")
PRIMARY = tuple(s+"_main" for s in TASKS) + ("food_meter","letters_meter")


def records():
    panels = {}
    for panel in PANELS:
        for source in TASKS:
            if source == "external" and panel == "meter":
                continue
            key = source+"_"+panel
            r = json.loads((BASE/"results"/(key+".json")).read_bytes())
            if (r["panel"], r["source"]) != (panel, source):
                raise ValueError(f"Different condition {key}")
            panels[key] = r
    return panels


def summarise(key, r):
    row = dict(tag=key, frames=r["frames"], windows=r["windows"], payload=r["payload"],
               clean_loss_pp=r["clean_loss_pp"], model_bytes=r["parameter_bytes"],
               pilot_table_bytes=r["reference_table_bytes"])
    for k in ("detection","fixed","selectors"):
        row[k+"_passed"] = r.get("passed",{}).get(k)
    for k in ("switch","probe1","probe2","probe4","energy"):
        d = r["detection"][k]
        for metric in ("sensitivity","false_alarm_rate","balanced_accuracy","within_two_rate",
                       "mean_delay","mean_return_delay"):
            row[k+"_"+metric] = d[metric]
    d = r["detection"]["switch"]
    row.update(d["confusion"], episodes=d["episodes"], missed=d["missed"],
               transitions=d["transitions"]["true_changes"],
               exact_transitions=d["transitions"]["exact_changes"])
    for name in ("full","context","raw"):
        row[name+"_windows"] = r["policies"]["switch"]["modes"][name]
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
        raise ValueError("CSV does not match the published data")
    return len(PANELS)*len(TASKS)-1


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    if cli.parse_args().write:
        TARGET.write_text(render(),encoding="utf-8",newline="\n")
    print("Verified", verify(), "rows")
