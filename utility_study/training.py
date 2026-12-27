"""Logged development windows and grouped training. No evaluation targets."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from drift_study import experiment as old, lock, meter as first, retest_meter as second
from gdm_estimators.structural import StructuralChannelSwitch
from gdm_estimators.utility import CostAwareRecovery, history
from physical_study.audit import _equal, _require
from physical_study.common import feature_digest, digest
from . import design as d, inputs, legacy

BASE = Path(__file__).parent
TRAIN = BASE/"training_data"
CACHE = BASE.parent/".research"/"drift"
TAGS = tuple(s+"_sim" for s in d.TASKS)+tuple(s+"_meter" for s in d.PHYSICAL)
LOGS = ((first,"meter",""),(second,"retest_meter","retest_"))


def fit_channel(x,z,seed):
    _require(x.shape == z.shape and len(z)==d.CAL, "Expected calibration only")
    return StructuralChannelSwitch(random_state=seed).fit(
        x[:d.FIT], z[:d.FIT], validation=(x[d.FIT:],z[d.FIT:]))


def measurement(row):
    x,z = row["x"],row["z"]
    p = {k:row[k] for k in ("probe_x","probe_z","states")}
    p["query"] = x[d.CAL:].reshape(d.W,32,-1)
    return x[:d.CAL],z[:d.CAL],p


def _historical(s,records):
    sessions = []
    for module,folder,prefix in LOGS:
        ref = lock.read(lock.BASE/(prefix+"acquisition.json"))
        _equal(ref["manifest_sha256"],digest(records/folder/"manifest.json"),"Development recording")
        sessions.append(list(module.runs(s,records/folder)))
    for i,(a,b) in enumerate(zip(*sessions,strict=True)):
        _require(np.array_equal(np.sort(a["ids"]),np.sort(b["ids"])), "Unpaired archive IDs")
        yield s+"_meter",i,(a,b)


def jobs(records):
    for s in d.TASKS:
        a = inputs.data(s)
        for i in range(5):
            yield s+"_sim",i,{k:a[k][i] for k in ("cal","dev","dev_ids","dev_y")}
    for s in d.PHYSICAL:
        yield from _historical(s,records)


def _windows(channel,p,ids,labels):
    f,t,pred = history(channel,p["query"],p["probe_x"],p["probe_z"])
    width = p["query"].shape[1]
    return dict(free=f,paid=t,pred=pred.astype("u1"),
                ids=ids.reshape(d.W,width),labels=labels.reshape(d.W,width).astype("u1"))


def _log(q):
    return {k:feature_digest(q[k]) for k in ("query","probe_x","probe_z")}


def _work(job):
    tag,i,example = job
    s,kind = tag.split("_")
    rows, logs = [], []
    with threadpool_limits(limits=1):
        if kind=="sim":
            z = example["cal"]
            x,_ = d.calibration(z,s,i,True)
            channel = fit_channel(x,z,d.SEEDS[i])
            panels = d.panels(z,example["dev"],s,i,True)
            for name,p in panels.items():
                rows.append(_windows(channel,p,example["dev_ids"],example["dev_y"]))
                logs.append(dict(name=name,inputs=_log(p),calibration=feature_digest(x)))
        else:
            for (module,folder,_),row in zip(LOGS,example,strict=True):
                x,z,p = measurement(row)
                channel = fit_channel(x,z,module.SEEDS[i])
                y = _measured_labels(s,row["ids"])
                rows.append(_windows(channel,p,row["ids"],y))
                logs.append(dict(name=folder,inputs=_log(p),calibration=feature_digest(x),
                                 record=row["metadata"]["sha256"]))
    a = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    return tag,a,dict(rep=i,logs=logs)


def _measured_labels(s,ids):
    hashes = lock.read(legacy.old.REFERENCE/"release.json")["sha256"]
    path = legacy.old.REFERENCE/(s+".npz")
    _require(np.isin(ids,first._reference(s)["ids"]).all(),"Invalid historical image")
    return legacy._dev_labels(path,hashes["paired_study/results/"+path.name],s,ids)


def _validate(tag,a,runs):
    s,kind = tag.split("_")
    sim = kind=="sim"
    width,count = (64,128) if sim else (32,32)
    _require(set(a)=={"free","paid","pred","labels","ids"} and
             [r["rep"] for r in runs]==list(range(5)), "Historical group roster")
    for k,shape in (("free",(10,)),("paid",(4,7)),("pred",(3,width)),
                    ("labels",(width,)),("ids",(width,))):
        _require(a[k].shape==(5,count,*shape) and np.isfinite(a[k]).all(), "Bad "+k)
    _require(a["pred"].dtype==a["labels"].dtype==np.uint8 and
             max(a["pred"].max(),a["labels"].max())<(49 if s=="k49" else inputs.sources.CLASSES[s]),
             "Wrong development classes")
    if sim:
        src = inputs.data(s)
        for k,name in (("ids","dev_ids"),("labels","dev_y")):
            _require(np.array_equal(a[k].reshape(5,-1),np.tile(src[name],(1,len(d.STATES)))),
                     "Wrong development "+k)
    else:
        expected = np.concatenate([m._reference(s)["ids"] for m,_,_ in LOGS],axis=1)
        _require(np.array_equal(expected,a["ids"].reshape(5,-1)) and
                 np.array_equal(a["labels"].reshape(5,-1),_measured_labels(s,expected)),
                 "Wrong measurement archive")
    groups = [np.unique(v) for v in a["ids"]]
    inputs._disjoint(*groups)
    _require(all(len(v)==width*d.W for v in groups),"Incomplete development set")


def train(tag,folder=TRAIN):
    _require(tag in TAGS,"Unknown task")
    a,runs = old.read(folder,tag)
    _validate(tag,a,runs)
    rows = a["ids"].shape[1]
    matrix = [a[k].reshape(-1,*a[k].shape[2:]) for k in ("free","paid","pred","labels")]
    return CostAwareRecovery().fit(*matrix,np.repeat(np.arange(5),rows))


def record(tag,policy):
    return dict(tag=tag,width=policy.width_,model_bytes=policy.parameter_bytes_,
                average=policy.average_budget_gain_.tolist(),mean_gain=policy.average_action_gain_.tolist(),
                oof=feature_digest(policy.oof_modes_))


def build(records=CACHE,folder=TRAIN,workers=1,write=False):
    if write:
        folder.mkdir(exist_ok=False)
    groups = {tag:[] for tag in TAGS}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for tag,data,info in pool.map(_work,jobs(records)):
            groups[tag].append((data,info))
            print("Historical",tag,info["rep"],flush=True)
    stats = []
    for tag,group in groups.items():
        (old._save if write else old._compare)(folder,tag,group)
        stats.append(record(tag,train(tag,folder)))
    path = folder/"models.json"
    if write:
        lock.write_json(path,stats)
    _equal(stats,lock.read(path),"Training summary")
    print("Verified",len(stats),"grouped development fits")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records",type=Path,default=CACHE)
    cli.add_argument("--workers",type=int,default=1)
    cli.add_argument("--write",action="store_true")
    build(**vars(cli.parse_args()))
