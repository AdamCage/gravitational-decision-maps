"""Bind all decisions before scoring and verify the split and channel design."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from physical_study.audit import _object, _require
from physical_study.common import feature_digest, digest
from physical_study import check_meter
from . import audit, channels, experiment, fresh, measurements

BASE = Path(__file__).parent
LOCK = BASE/"decisions.json"


def text_digest(path):
    return sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def read(path):
    return json.loads(path.read_bytes(),object_pairs_hook=_object)


def roster():
    return {name:(kind,*pair) for kind in experiment.FAMILIES
            for name,pair in experiment.roster(kind).items()}


def _verify_sim(folder,source,reports):
    with np.load(folder/f"{source}_multiple.npz",allow_pickle=False) as data:
        z = data["source/z"]
        ids = data["ids"]
    _require(z.shape==(5,2304,audit.CLASSES[source]) and z.dtype==np.float64 and
             np.isfinite(z).all() and np.max(abs(z.mean(2)))<1e-10 and
             np.max(abs((z*z).mean(2)-1.))<1e-10,"Invalid source head")
    if source!="external":
        ref = check_meter._reference(source,None)
        _require(np.array_equal(ids,ref["ids"]),"Synthetic source IDs")
        for i,row in enumerate(z):
            _require(np.array_equal(row[1280:].astype("f2").argmax(1),ref["clean"][i]),
                     "Source scores disagree with original classifier")
    sims = [channels.simulate(row,source,i) for i,row in enumerate(z)]
    main = reports[source+"_multiple"]["runs"]
    for key in channels.CONDITIONS:
        tag = source+"_"+key
        with np.load(folder/(tag+".npz"),allow_pickle=False) as data:
            _require(np.array_equal(ids,data["ids"]) and
                     np.array_equal(data["blocks"],np.tile(np.arange(1024)//32,(5,1))),"Query split")
            _require(("events" in data)==(key in sims[0][2]),"Missing or unexpected event counts")
            for i,(cal,test,events) in enumerate(sims):
                run = reports[tag]["runs"][i]
                for field in ("methods","adaptive","selected","axes_model","no_context"):
                    _require(run[field]==main[i][field],"Changed calibration across stress tests")
                _require(run["rep"]==i and run["seed"]==channels.SEEDS[i],"Repeat seed")
                for name,expected in (("calibration",cal),("teacher",z[i,:1280]),
                                      ("received",test[key]),("test_source",z[i,1280:])):
                    _require(feature_digest(expected)==run[name+"_sha256"],name+" SHA-256")
                for name,expected in (("val/teacher",z[i,1024:1280]),("val/identity",cal[1024:]),
                                      ("test/raw",test[key]),("test/clean",test["clean"])):
                    _require(np.array_equal(data[name][i],expected.argmax(1)),tag+" "+name)
                if key in events:
                    _require(np.array_equal(data["events"][i],events[key]),"Incorrect stratum")
    return ids


def _verify_old(root,tag,r):
    original,p = measurements._published(tag)
    with np.load(root/(tag+".npz"),allow_pickle=False) as data:
        for name in p:
            if name in ("test/selected","test/clean_profile","test/quant","labels",
                        "alternative/sent"):
                continue
            _require(np.array_equal(data[name],p[name]),tag+" changed published "+name)
    for i,run in enumerate(r["runs"]):
        old = original["runs"][i]
        _require(run["rep"]==i and run["seed"]==measurements.SEEDS[i],"Repeat order")
        for name,row in old["methods"].items():
            _require(row==run["methods"][name],"Previous finalist changed")


def _verify_fresh(folder,tag,r):
    s = r["source"]
    n = 18800 if s=="letters" else 25248
    perm = np.random.default_rng(625007).permutation(n)
    expected = perm[14500:18340].reshape(5,768)
    with np.load(folder/(tag+".npz"),allow_pickle=False) as data:
        _require(np.array_equal(expected,data["ids"]) and
                 np.array_equal(np.tile(np.arange(768)//32,(5,1)),data["blocks"]),
                 "New duration split")
    for i,run in enumerate(r["runs"]):
        record = run["record"]
        _require(run["rep"]==i and record["source"]==s and record["rep"]==i and
                 record["seed"]==run["seed"]==fresh.SEEDS[i] and record["round_trip"],
                 "Fresh metadata")
    return expected


def validate(folder):
    expected = roster()
    reports = {}
    files = {}
    _require(len(expected)==41,"Incomplete design")
    for ext in (".json",".npz"):
        _require(set(p.stem for p in folder.glob("*"+ext))==expected.keys(),"Decision roster")
    for tag,group in expected.items():
        path = folder/(tag+".json")
        checked = audit.verify(path)
        r = reports[tag] = read(path)
        _require((r["kind"],r["source"],r["condition"])==group and r["tag"]==tag,"Wrong panel")
        _require(checked["replicates"]==(1 if tag.startswith("pluto_") else 5),"Replicate count")
        files[tag] = dict(json=text_digest(path),npz=r["decisions_sha256"])
        with np.load(path.with_suffix(".npz"),allow_pickle=False) as data:
            _require([int(a.sum()) for a in data["abstain"]]==
                     [run["abstentions"] for run in r["runs"]],"Abstention totals")
    for s in channels.SOURCES:
        ids = _verify_sim(folder,s,reports)
        if s!="external":
            new = _verify_fresh(folder,"fresh_"+s,reports["fresh_"+s])
            _require(not np.intersect1d(ids,new).size,"Duration test reused")
    for tag in measurements.TAGS:
        _verify_old(folder,tag,reports[tag])
    return files


def bind(folder,archive,output):
    files = validate(folder)
    info = dict(registration="2a0544f71c53ace1728ee9d177b053cdc16e1d5e",files=files,
                fresh_archive=dict(bytes=archive.stat().st_size,sha256=digest(archive)))
    with output.open("x",encoding="utf-8",newline="\n") as f:
        json.dump(info,f,indent=2)
        f.write("\n")


def verify(folder=experiment.DEST,lock=LOCK):
    evidence = read(lock)
    _require(validate(folder)==evidence["files"],"Files differ from the prediction release")
    return evidence


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder",type=Path,default=experiment.DEST)
    cli.add_argument("--lock",type=Path,default=LOCK)
    cli.add_argument("--bind-zip",type=Path)
    args = cli.parse_args()
    if args.bind_zip:
        bind(args.folder,args.bind_zip,args.lock)
    print("Verified panels",len(verify(args.folder,args.lock)["files"]))
