"""Readable summaries of all tariffs and comparisons at the primary price."""
import argparse
import csv
import io
from pathlib import Path

from drift_study import lock
from . import design as d, experiment as ex, scoring

BASE = Path(__file__).parent
KEYS = [s+"_main" for s in d.TASKS]+[s+"_meter" for s in d.PHYSICAL]


def records():
    panels = {}
    for tag,(s,p) in ex.roster().items():
        r = lock.read(BASE/"results"/(tag+".json"))
        if (r["source"],r["panel"])!=(s,p):
            raise ValueError("Unexpected panel "+tag)
        panels[tag]=r
    return panels


def _stats(r,k,price):
    a = r["summary"][k]
    info = dict(frames=r["frames"],width=r["payload"],windows=r["windows"],correct=a["correct"],
                accuracy_pct=a["accuracy"]*100,balanced_pct=a["balanced_accuracy"]*100,
                probes=a["probes"],throughput_pct=a["throughput"]*100,
                utility_pct=100*(a["correct"]-price*a["probes"])/r["frames"])
    info.update({"mode_"+n:c for n,c in zip(scoring.MODES,a["modes"],strict=True)})
    info.update({"probes_"+str(n):c for n,c in zip(d.BUDGETS,a["budgets"],strict=True)})
    return info


def _compare(row,name,c):
    for k in ("delta_pp","utility_pp","throughput_pp","wins","losses"):
        row[name+"_"+k] = c[k]
    for k in ("ci95_pp","paired2_ci95_pp","fits_ci95_pp","accuracy_ci95_pp","throughput_ci95_pp"):
        row[name+"_lo_"+k],row[name+"_hi_"+k] = c[k]


def _rows(panels):
    for tag,r in panels.items():
        for i,p in enumerate(r["prices"]):
            diag = p["diagnostics"]
            row = dict(tag=tag,price=p["price"],**_stats(r,"active"+str(i),p["price"]),
                       oracle_pct=100*r["oracle"]["accuracy"])
            for name in ("context","raw"):
                for m,v in diag["action_mse"][name].items():
                    row[name+"_"+m] = v
            for scope,v in diag["purchase"].items():
                row.update({scope+"_"+k:n for k,n in v.items()})
            for k,c in p["contrasts"].items():
                _compare(row,"global" if k.startswith("global") else k,c)
            yield row


def _comparisons(panels):
    for tag,r in panels.items():
        for k in scoring.NAMES:
            row = dict(tag=tag,reference=k,**_stats(r,k,d.PRIMARY))
            if k!=scoring.PRIMARY:
                _compare(row,"active_minus_reference",r["contrasts"][k])
            yield row


def _csv(rows):
    stream = io.StringIO(newline="")
    writer = None
    for row in rows:
        if writer is None:
            writer = csv.DictWriter(stream,fieldnames=row.keys(),lineterminator="\n")
            writer.writeheader()
        writer.writerow({k:f"{v:.8f}" if isinstance(v,float) else v for k,v in row.items()})
    return stream.getvalue()


def verify(write=False):
    panels = records()
    counts = {}
    for name,fn in (("summary",_rows),("comparisons",_comparisons)):
        rendered = _csv(fn(panels))
        path = BASE/(name+".csv")
        if write:
            path.write_text(rendered,encoding="utf-8",newline="\n")
        if path.read_text(encoding="utf-8")!=rendered:
            raise ValueError("Changed "+name+" CSV")
        counts[name] = len(rendered.splitlines())-1
    return counts


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write",action="store_true")
    print(verify(cli.parse_args().write))
