"""Join frozen decisions to reference classes and verify the full study offline."""
import argparse
import json
from pathlib import Path

import numpy as np

from physical_study import audit as previous
from physical_study.audit import _equal, _require
from physical_study.common import digest
from . import external, lock, scoring, experiment

BASE = Path(__file__).parent
OUTPUT = BASE/"results"


def _bind_external(data,folder):
    with np.load(folder/"external_multiple.npz",allow_pickle=False) as f:
        ids = f["ids"].ravel()
        z = f["source/z"]
    _require(np.array_equal(ids,data.test_ids),"Changed external test order")
    _require(np.array_equal(z[:,:1280],data.calibration) and
             np.array_equal(z[:,1280:].reshape(5120,46),data.test),
             "Different external source scores")
    actual = external._fingerprint(data)
    for r in lock.read(folder/"external_multiple.json")["runs"]:
        _require(r["input_sha256"]==actual,"External score cache mismatch")
    return ids


def reveal(folder,output):
    data = external.inputs()
    order = _bind_external(data,folder)
    labels = external.labels(data)
    with (output/"external_labels.npz").open("xb") as f:
        np.savez_compressed(f,ids=order,labels=labels,hashes=data.test_hashes)
    with (output/"external_source.json").open("x",encoding="utf-8",newline="\n") as f:
        json.dump(dict(meta=data.meta,sha256=digest(output/"external_labels.npz"),
                       fingerprint=external._fingerprint(data)),f,indent=2)
        f.write("\n")


def references(output,check_source=False,folder=experiment.DEST):
    info = lock.read(output/"external_source.json")
    path = output/"external_labels.npz"
    _require(digest(path)==info["sha256"],"External label archive digest")
    with np.load(path,allow_pickle=False) as f:
        ids,y,h = f["ids"],f["labels"],f["hashes"]
    _require(len(ids)==len(np.unique(ids))==len(np.unique(h))==5120 and
             np.max(ids)<13800 and np.min(ids)>=0 and
             y.shape==(5120,) and y.dtype.kind in "iu" and y.min()>=0 and y.max()<46,
             "External ID or class mismatch")
    from hashlib import sha256
    _require(sha256(h).hexdigest()==info["meta"]["test_sha256"] and
             info["meta"]["archive_sha256"]==external.ARCHIVE_SHA256,"External pixel hashes")
    if check_source:
        source = external.inputs()
        _require(np.array_equal(_bind_external(source,folder),ids) and
                 np.array_equal(external.labels(source),y),"Wrong UCI labels")
    out = dict(external=(ids,y))
    for name in ("food","letters"):
        with np.load(previous.REFERENCE/(name+".npz"),allow_pickle=False) as f:
            original = f["labels"]
        previous._check_labels(name,np.arange(len(original)),original)
        out[name] = (None,original)
    return out


def _metrics(runs):
    # Each run in a report has equal row count and width.
    stats = {}
    for key in runs[0]["errors"]:
        values = [r["errors"][key] for r in runs]
        stats[key] = dict(mae=float(np.mean([m["mae"] for m in values])),
                          rmse=float(np.sqrt(np.mean([m["mse"] for m in values]))),
                          multiple=sum(m["multiple"] for m in values),
                          large=sum(m["large"] for m in values))
    return dict(errors=stats,coupled=[r["adaptive"]["config"]["coupled"] for r in runs],
                median_fit_seconds=float(np.median([r["fit_seconds"]["adaptive"] for r in runs])),
                median_predict_seconds=float(np.median([r["predict_seconds"] for r in runs])))


def evaluate(folder=experiment.DEST,output=OUTPUT,*,write=False,check_source=False):
    lock.verify(folder)
    if write:
        output.mkdir(exist_ok=False,parents=True)
        reveal(folder,output)
    refs = references(output,check_source,folder)
    flags = {}
    for tag,(kind,source,condition) in lock.roster().items():
        path = folder/(tag+".json")
        ref_ids,y = refs[source]
        with np.load(path.with_suffix(".npz"),allow_pickle=False) as f:
            ids = f["ids"]
        if ref_ids is not None:
            _require(np.array_equal(ids.ravel(),ref_ids),"Changed external ordering")
            labels = y.reshape(ids.shape)
        else:
            labels = y[ids]
        metrics = scoring.score(path,labels)
        metrics.update(tag=tag,source=source,kind=kind,condition=condition,
                       **_metrics(lock.read(path)["runs"]))
        destination = output/path.name
        if write:
            with destination.open("x",encoding="utf-8",newline="\n") as f:
                json.dump(metrics,f,indent=2,allow_nan=False)
                f.write("\n")
        else:
            _equal(metrics,lock.read(destination),tag)
        if condition=="multiple" or kind=="fresh":
            flags[tag] = metrics["passed"]
    expected = {name+".json" for name in lock.roster()} | {"external_source.json","external_labels.npz"}
    _require({p.name for p in output.iterdir() if p.is_file()}==expected,"Incomplete result roster")
    return dict(reports=len(lock.roster()),verified=not write,primary=flags,
                simulation_passed=all(flags[s+"_multiple"] for s in ("food","letters","external")),
                measurement_passed=all(flags["fresh_"+s] for s in ("food","letters")))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=OUTPUT)
    cli.add_argument("--write",action="store_true",help="Unblind only after the decision release")
    cli.add_argument("--check-source",action="store_true",help="Reopen the original UCI archive")
    args = cli.parse_args()
    print(json.dumps(evaluate(output=args.out,write=args.write,check_source=args.check_source),indent=2))
