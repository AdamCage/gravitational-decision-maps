"""Only after a decision release, align classes and compute all registered outcomes."""
import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from drift_study import lock, experiment as old, sources
from physical_study.audit import _equal, _require
from physical_study.common import digest
from . import audit, design as d, experiment as ex, gates, inputs, k49, legacy, meter, scoring, traffic

BASE = Path(__file__).parent
OUTPUT = BASE/"results"


def _extract(s,src):
    if s=="k49":
        return k49.test_targets(src["ids"],src["hashes"])
    return legacy.test_targets(s,src["ids"])


def _targets(output,write,check_source):
    aligned = {}
    path = output/"targets.npz"
    sources_by_name = {s:inputs.data(s) for s in d.TASKS}
    if write:
        fields = {}
        for s,src in sources_by_name.items():
            fields[s+"/ids"] = src["ids"]
            fields[s+"/labels"] = _extract(s,src)
        fields["k49/hashes"] = sources_by_name["k49"]["hashes"]
        with path.open("xb") as file:
            np.savez_compressed(file,**fields)
    with np.load(path,allow_pickle=False) as archive:
        _require(len(archive.files)==9 and len(set(archive.files))==9,"Target fields")
        for s,src in sources_by_name.items():
            ids = src["ids"]
            y = archive[s+"/labels"]
            _require(np.array_equal(archive[s+"/ids"],ids) and y.shape==ids.shape and
                     y.dtype.kind in "iu" and y.min()>=0 and y.max()<src["cal"].shape[-1],
                     "Incorrect query order or classes")
            if s=="k49":
                _require(np.array_equal(archive["k49/hashes"],src["hashes"]),"K49 pixels")
            elif s=="external":
                with np.load(lock.BASE/"results"/"targets.npz",allow_pickle=False) as earlier:
                    _require(np.array_equal(earlier["ids"],ids) and np.array_equal(earlier["labels"],y),
                             "Different UCI alignment")
            else:
                _require(np.array_equal(y,sources.test_targets(s,ids)),"Different legacy labels")
            if check_source:
                _require(np.array_equal(y,_extract(s,src)),"Source labels")
            aligned[s] = ids,y
    return aligned


def _write_or_check(path,report,write):
    if write:
        lock.write_json(path,report)
    _equal(report,lock.read(path),path.name)


def _traffic(output,write,records):
    path = output/"traffic.json"
    if records is not None:
        _write_or_check(path,traffic.report(records,ex.OUTPUT),write)
    traces = lock.read(audit.ACQUISITION)["records"]
    counts = lock.read(path)
    for s in d.PHYSICAL:
        amounts = counts[s+"_meter"]
        for k,key in (("probes","all_probe_bytes"),("payload","payload_bytes")):
            _equal(sum(r["cost"][k]["bytes"] for r in traces.values() if r["source"]==s),
                   amounts[key],"Measured bytes")
        selected = amounts["probe_bytes"]
        _require(set(selected)==set(scoring.NAMES) and
                 all(type(v)is int and 0<=v<=amounts["all_probe_bytes"] for v in selected.values())
                 and selected["b0"]==0 and selected["b8"]==amounts["all_probe_bytes"],
                 "Counterfactual byte accounting")
    return lock.checksum(path)


def evaluate(output=OUTPUT,write=False,records=None,check_source=False):
    audit.verify(records)
    if write:
        _require(records is not None,"Use the entire logged acquisition")
        output.mkdir(exist_ok=False)
    aligned = _targets(output,write,check_source)
    results = {}
    for tag,(s,p) in ex.roster().items():
        a,_ = old.read(ex.OUTPUT,tag)
        ids = a["ids"]
        if p=="meter":
            _require(np.array_equal(ids.reshape(5,-1),meter._reference(s)["ids"]),"Measured ID order")
            y = sources.test_targets(s,ids)
        else:
            order,labels = aligned[s]
            _require(np.array_equal(ids.reshape(5,-1),order),"Unexpected test ID")
            y = labels.reshape(ids.shape)
        report = results[tag] = dict(source=s,panel=p,**scoring.score(a,y))
        _write_or_check(output/(tag+".json"),report,write)
    summary = dict(panels=len(results),decisions=lock.checksum(audit.FROZEN),
                   targets=digest(output/"targets.npz"),traffic=_traffic(output,write,records),
                   **gates.combined(results))
    _write_or_check(output/"summary.json",summary,write)
    _require({p.name for p in output.iterdir() if p.is_file()}==
             {key+".json" for key in results}|{"targets.npz","summary.json","traffic.json"},
             "Results roster")
    return summary


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records",type=Path)
    cli.add_argument("--check-source",action="store_true")
    cli.add_argument("--write",action="store_true")
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        report = evaluate(**vars(args))
    print("Panels",report["panels"])
    for family in ("simulation","measurement"):
        print(family,report[family]["passed"])
