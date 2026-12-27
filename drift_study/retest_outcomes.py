"""Lock unlabeled outputs before extracting the third UCI subset's targets."""
import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from physical_study.audit import _equal, _require
from gdm_estimators.adaptive import _response
from physical_study.common import digest, feature_digest
from . import lock, retest as rt, retest_audit, retest_score, retest_sources, sources

BASE = Path(__file__).parent
OUTPUT = BASE/"retest_results"
LOCK = BASE/"retest_hashes.json"
ACQUISITION = BASE/"retest_acquisition.json"


def _keys():
    return lock._expected_keys() | {"clean_v2"} | {
        prefix+k for k in rt.BUDGET for prefix in ("struct/","mode/","pred/","error/")}


def _verify_split(s, source):
    ids = source["ids"]
    _require(ids.shape == (5,640) and len(np.unique(ids)) == 3200, "Invalid retest IDs")
    if s != "external":
        _require(np.array_equal(ids, retest_sources._legacy_ids(s)), "Wrong legacy query assignment")
    else:
        _require(source["hashes"].shape == ids.shape and len(np.unique(source["hashes"])) == ids.size,
                 "Duplicate external pixel hashes")
        with np.load(BASE/"external.npz",allow_pickle=False) as archive:
            _require(not np.intersect1d(ids, archive["ids"]).size and
                     not np.intersect1d(source["hashes"], archive["hashes"]).size,
                     "Reused second subset")
        with np.load(BASE.parent/"adaptive_study"/"results"/"external_labels.npz",
                     allow_pickle=False) as archive:
            _require(not np.intersect1d(ids, archive["ids"]).size and
                     not np.intersect1d(source["hashes"], archive["hashes"]).size,
                     "Reused first subset")


def _replay_probes(data, info, cal, z, panel):
    """Reconstruct gain and scale from raw inputs, independently of saved diagnostics."""
    lock._raw_check(data,info,cal,z,panel)
    e = cal[:rt.FIT] - z[:rt.FIT]
    bank = _response(e)
    _equal(feature_digest(bank),info["side_sha256"],"Fitted response matrix")
    count = int((np.count_nonzero(bank,axis=1) > 1).sum())
    _equal(count,info["coupled"],"Coupled rows")
    level = float(np.median(np.sqrt(np.mean(e**2,axis=1))))
    _equal(level,info["reference_rms"],"Calibration scale")
    side = np.abs(bank - np.eye(len(bank))).sum(axis=1)
    inverse = np.linalg.inv(bank)
    for k,n in rt.BUDGET.items():
        for j,err in enumerate(panel["probe_x"][:,:n]-panel["probe_z"][:,:n]):
            mass = np.abs(err @ inverse)
            g = (np.abs(err).sum()-mass.sum()) / (.01 + (mass @ side).sum())
            rms = np.median(np.sqrt(np.mean(err**2,axis=1)))
            expected = (g, (rms+.1)/(level+.1), rms)
            _require(np.allclose(data["struct/"+k][j,:3],expected,atol=1e-12,rtol=1e-12),
                     f"Incorrect structural diagnostics for {k} window {j}")


def audit(records=None):
    acquisition = lock.read(ACQUISITION)
    _require({p.name for p in rt.DEST.iterdir() if p.is_file()} ==
             {t+ext for t in rt.roster() for ext in (".json",".npz")}, "Retest file roster")
    files = {}
    for source in rt.INPUTS:
        d = rt.source_data(source)
        _verify_split(source,d)
        sims = [rt.generate(z,source,i) for i,z in enumerate(d["z"])]
        measured = source in rt.meter.SOURCES
        physical = list(rt.meter.runs(source,records)) if records is not None and measured else []
        fits = {}
        for tag,(s,p) in rt.roster().items():
            if s != source:
                continue
            data, configs = rt.ex.read(rt.DEST,tag)
            seeds = rt.meter.SEEDS if p == "meter" else rt.SEEDS
            ids = rt.meter._reference(s)["ids"] if p == "meter" else d["ids"]
            _require(data.keys() == _keys() and len(configs) == 5 and
                     all(a.shape[0] == 5 for a in data.values()), "Missing outputs")
            _require(np.array_equal(ids,data["ids"].reshape(5,-1)), tag+" ID alignment")
            for i,info in enumerate(configs):
                a = {k:v[i] for k,v in data.items()}
                _require(info["source"] == s and info["rep"] == i and info["panel"] == p
                         and info["seed"] == seeds[i] and info["d"] == sources.CLASSES[s], "Fit order")
                _require(set(info["extra"]) == {"sparse","neural"} and
                         all(type(info[k]) is int and info[k] > 0
                             for k in ("parameter_bytes","previous_bytes")), "Invalid models")
                retest_audit.check(a,info)
                for key in ("clean_switch","clean_v2"):
                    _require(a[key].shape == a["clean"].shape and a[key].dtype == np.uint8 and
                             a[key].max() < info["d"], "Bad clean outputs")
                if p != "meter":
                    fit = {k:info[k] for k in ("coupled","reference","reference_rms","side_sha256","extra")}
                    _equal(fits.setdefault(i,fit),fit,"Model changed across stress panels")
                    x,panels = sims[i]
                    _replay_probes(a,info,x,d["z"][i],panels[p])
                else:
                    _equal(acquisition["records"][f"{s}_h2d_{i}.json"],info["record"],"Recording ID")
                    _require(np.array_equal(a["states"],rt.meter.meter_states(s,i)), "Scale order")
                    if physical:
                        x,panels = rt.inputs(s,i,physical[i])
                        _equal(info["record"],physical[i]["metadata"],"Timing metadata")
                        _replay_probes(a,info,x,physical[i]["z"],panels[p])
            files[tag] = dict(json=lock.checksum(rt.DEST/(tag+".json")),npz=digest(rt.DEST/(tag+".npz")))
    _require(len(files) == 20,"Missing retest panels")
    return dict(registration=acquisition["registration"], archive=acquisition["zip_sha256"],
                acquisition=lock.checksum(ACQUISITION), files=files)


def verify(records=None):
    _equal(lock.read(LOCK), audit(records), "Retest archive")
    return True


def _targets(output, write, check_source):
    third = rt.source_data("external")
    path = output/"targets.npz"
    ids, hashes = third["ids"],third["hashes"]
    if write:
        labels = retest_sources.test_targets("external",ids,hashes)
        with path.open("xb") as f:
            np.savez_compressed(f, ids=ids, hashes=hashes, labels=labels)
    with np.load(path,allow_pickle=False) as f:
        _require(np.array_equal(ids,f["ids"]) and np.array_equal(hashes,f["hashes"]), "New labels out of order")
        y = f["labels"]
    _require(y.shape == ids.shape and y.dtype.kind in "iu" and y.min()>=0 and y.max()<46,"Bad UCI targets")
    if check_source:
        for s in rt.INPUTS:
            original = rt.source_data(s)
            new = retest_sources.build(s)
            _require(all(np.array_equal(original[k],new[k]) for k in original), s+" changed scores")
        _require(np.array_equal(y,retest_sources.test_targets("external",ids,hashes)), "Wrong UCI targets")
    return y


def evaluate(output=OUTPUT, write=False, check_source=False, records=None):
    verify(records)
    if write:
        output.mkdir(exist_ok=False,parents=True)
    third = _targets(output,write,check_source)
    results = {}
    for tag,(s,_) in rt.roster().items():
        data, runs = rt.ex.read(rt.DEST,tag)
        ids = data["ids"]
        y = third.reshape(ids.shape) if s=="external" else sources.test_targets(s,ids)
        report = results[tag] = retest_score.score(data,runs,y)
        path = output/(tag+".json")
        if write:
            lock.write_json(path,report)
        else:
            _equal(report,lock.read(path),tag)
    summary = dict(panels=len(results), decisions=lock.checksum(LOCK),
                   external_targets=digest(output/"targets.npz"), **retest_score.combined(results))
    if write:
        lock.write_json(output/"summary.json",summary)
    else:
        _equal(summary,lock.read(output/"summary.json"),"Retest conclusions")
    _require({p.name for p in output.iterdir() if p.is_file()} ==
             {tag+".json" for tag in results} | {"summary.json","targets.npz"}, "Wrong result roster")
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("bind","verify","write","check"))
    cli.add_argument("--check-source",action="store_true")
    cli.add_argument("--records",type=Path)
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        if args.action == "bind":
            if args.records is None:
                cli.error("Measurement logs required to bind")
            lock.write_json(LOCK,audit(args.records))
        if args.action in ("bind","verify"):
            print("Verified decision archive",verify(args.records))
        else:
            print(json.dumps(evaluate(write=args.action=="write",check_source=args.check_source,
                                      records=args.records),indent=2))
