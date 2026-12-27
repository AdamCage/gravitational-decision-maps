"""Fit the registered models and freeze decisions. This module never scores test labels."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from gdm_estimators import PairedScoreRepair
from gdm_estimators.adaptive import AdaptiveScoreRepair, _apply
from paired_study.controls import train, LIMIT
from paired_study.external import classify
from physical_study.common import digest, feature_digest
from . import audit, baselines, channels, external, fresh, measurements
from .channels import FIT, CAL, QUERY, SOURCES, CONDITIONS

DEST = Path(__file__).parent/"predictions"
FAMILIES = ("sim","archive","fresh")


def roster(kind):
    if kind=="sim":
        return {f"{s}_{k}":(s,k) for s in SOURCES for k in CONDITIONS}
    if kind=="archive":
        return {tag:("food" if tag.startswith("food_") else "letters",tag) for tag in measurements.TAGS}
    if kind=="fresh":
        return {"fresh_"+s:(s,"h2d") for s in fresh.SOURCES}
    raise ValueError("Invalid study family")


def _synthetic(source, records):
    if source=="external":
        data = external.inputs()
        for i,block in enumerate(data.calibration):
            sl = slice(i*QUERY,(i+1)*QUERY)
            yield dict(z=np.vstack((block,data.test[sl])),ids=data.test_ids[sl],rep=i,
                       external_digest=external._fingerprint(data))
    else:
        for record in measurements.runs(source+"_h2d",records=records):
            yield {k:record[k] for k in ("z","ids","rep")}


def jobs(kind, records=measurements.RECORDS, recordings=fresh.RECORDS):
    if kind=="sim":
        for source in SOURCES:
            for row in _synthetic(source,records):
                row.update(source=source,seed=channels.SEEDS[row["rep"]],
                           blocks=np.arange(QUERY)//32)
                yield kind,source,row
    elif kind=="fresh":
        for source in fresh.SOURCES:
            for row in fresh.runs(source,recordings,labels=False):
                row.update(source=source)
                yield kind,"fresh_"+source,row
    elif kind=="archive":
        for tag in measurements.TAGS:
            for row in measurements.runs(tag,records=records):
                row.pop("labels")
                yield kind,tag,row
    else:
        raise ValueError("Invalid study family")


def _decision(y):
    return y.argmax(1).astype(np.uint8)


def _classify(m,x):
    return classify(m,x).astype(np.uint8)


def _original(x,z,xv,zv,seed,entry):
    if "methods" in entry:
        return entry["methods"].copy(),entry["val"].copy(),None
    models,_,_ = train(x,z,xv,zv,seed)
    table = {k:dict(bytes=v.size,config=v.config,hits=v.hits) for k,v in models.items()}
    val = {k:_classify(m,xv) for k,m in models.items()}
    val["teacher"] = _decision(zv)
    if "student" not in table:
        table["student"] = dict(bytes=8,config=dict(unavailable=True),
                                hits=table["identity"]["hits"])
        val["student"] = val["identity"]
    bound = float(np.sqrt(z.shape[1]-1))
    val["range_reject"] = _reject(xv)
    table["range_reject"] = dict(bytes=8,config=dict(bound=bound),
                                  hits=int((val["range_reject"]==val["teacher"]).sum()))
    return table,val,models


def _reject(x):
    return _decision(np.where(abs(x)>np.sqrt(x.shape[1]-1)+1e-9,0.,x))


def _test_controls(models,entry,q):
    if models is None:
        return {k:v for k,v in entry["test"].items() if k not in
                ("selected","clean","quant","clean_profile")}
    out = {k:_classify(m,q) for k,m in models.items() if k!="identity"}
    out["raw"] = _decision(q)
    out.setdefault("student",out["raw"])
    out["range_reject"] = _reject(q)
    return out


def _fit(x,z,xv,zv,entry):
    seed = int(entry["seed"])
    table,val,models = _original(x,z,xv,zv,seed,entry)
    controls = baselines.fit_controls(x,z,xv,zv,seed)
    for k,m in controls.items():
        table[k] = dict(bytes=m.size,config=m.config,hits=m.hits)
        val[k] = _classify(m,xv)
    candidates,meta = {},{}
    times = {}
    variants = dict(context_boost=dict(pursuit=False),adaptive={},
                    axes_model=dict(profiles=False),no_context=dict(context=False))
    for k,options in variants.items():
        start = perf_counter()
        model = AdaptiveScoreRepair(random_state=seed,**options).fit(x,z,validation=(xv,zv))
        times[k] = perf_counter()-start
        candidates[k] = model
        meta[k] = dict(bytes=model.parameter_bytes_,hits=model.validation_hits_,
                       config=dict(seed=seed,coupled=model.n_coupled_,blend=model.blend_,
                                   margin=model.margin_,**options))
        if k in ("adaptive","context_boost"):
            val[k] = model.predict(xv).astype(np.uint8)
    table["context_boost"] = meta.pop("context_boost")
    winner = max((k for k,m in table.items() if m["bytes"]<=LIMIT),
                 key=lambda k:(table[k]["hits"],-table[k]["bytes"]))
    summary = dict(rep=entry["rep"],seed=seed,methods=table,selected=winner,
                   fit_seconds=times,**meta)
    return summary,val,models,controls,candidates


def _loss(z,q):
    e = q-z
    return dict(mae=float(abs(e).mean()),mse=float(np.mean(e*e)),
                large=int((abs(e)>.25).sum()),multiple=int(((abs(e)>.25).sum(1)>=2).sum()))


def _evaluate(q,z,clean,fit,entry,legacy):
    summary,val,models,controls,candidates = fit
    pred = _test_controls(models,entry,q)
    for k,m in controls.items():
        pred[k] = _classify(m,q)
    for k in ("context_boost","axes_model","no_context"):
        pred[k] = candidates[k].predict(q).astype(np.uint8)
    winner = summary["selected"]
    pred["selected"] = pred["raw" if winner=="identity" else winner]
    pred["clean"] = _decision(clean)
    old = legacy.transform(q)
    if not np.array_equal(pred["profile"],_decision(old)):
        raise ArithmeticError("Legacy model parity failed")
    model = candidates["adaptive"]
    start = perf_counter()
    fixed,skip = model.restore(q)
    runtime = perf_counter()-start
    pred["adaptive"] = _decision(fixed)
    pred["clean_adaptive"] = model.predict(clean).astype(np.uint8)
    mean,proto = model._components(q)
    ungated,_ = _apply(q,mean,proto,model.blend_,model.margin_,False)
    pred["ungated"] = _decision(ungated)
    pred["regression"] = _decision(mean)
    if not np.array_equal(pred["adaptive"][~skip],pred["ungated"][~skip]):
        raise ArithmeticError("Batch-dependent decision")
    diagnostics = {k:_loss(z,o) for k,o in (("raw",q),("profile",old),("adaptive",fixed),
                                           ("regression",mean),("ungated",ungated))}
    run = dict(summary,received_sha256=feature_digest(q),test_source_sha256=feature_digest(z),
               restored_sha256=feature_digest(fixed),errors=diagnostics,
               predict_seconds=runtime,abstentions=int(skip.sum()))
    data = {"ids":entry["ids"],"blocks":entry["blocks"],"abstain":skip}
    data.update({"val/"+k:v for k,v in val.items()})
    data.update({"test/"+k:v for k,v in pred.items()})
    return run,data


def work(job):
    kind,tag,row = job
    if "labels" in row:
        raise ValueError("Test labels must stay outside the fitting procedure")
    with threadpool_limits(limits=1):
        z,source,rep = row["z"],row["source"],row["rep"]
        if kind=="sim":
            x,queries,events = channels.simulate(z,source,rep)
            clean = queries["clean"]
        else:
            x = row["x"][:CAL]
            queries = {tag:row["x"][CAL:]}
            clean = z[CAL:]
            events = {}
        fit = _fit(x[:FIT],z[:FIT],x[FIT:],z[FIT:CAL],row)
        legacy = PairedScoreRepair().fit(x[:FIT],z[:FIT])
        results = {}
        for key,q in queries.items():
            name = tag+"_"+key if kind=="sim" else tag
            run,data = _evaluate(q,z[CAL:],clean,fit,row,legacy)
            run.update(calibration_sha256=feature_digest(x),teacher_sha256=feature_digest(z[:CAL]))
            if "external_digest" in row:
                run["input_sha256"] = row["external_digest"]
            if "metadata" in row:
                run["record"] = row["metadata"]
            if key in events:
                data["events"] = events[key]
            if kind=="sim" and key=="multiple":
                data["source/z"] = z
            results[name] = (run,data)
    return results


def _save(root,results,kind):
    for tag,(source,condition) in roster(kind).items():
        rows = results[tag]
        expected = 1 if tag.startswith("pluto_") else 5
        if [r[0]["rep"] for r in rows]!=list(range(expected)):
            raise ValueError(f"{tag}: missing or unordered repeats")
        keys = rows[0][1].keys()
        if any(set(data)!=set(keys) for _,data in rows):
            raise ValueError(f"{tag}: changed decision roster")
        output = root/(tag+".npz")
        with output.open("xb") as f:
            np.savez_compressed(f,**{k:np.stack([data[k] for _,data in rows]) for k in keys})
        info = dict(kind=kind,tag=tag,source=source,condition=condition,
                    decisions_sha256=digest(output),runs=[r[0] for r in rows])
        path = output.with_suffix(".json")
        with path.open("x",encoding="utf-8",newline="\n") as f:
            json.dump(info,f,indent=2,allow_nan=False)
            f.write("\n")
        audit.verify(path)
        print("Verified",tag,flush=True)


def predict(kind,out,workers=1,records=measurements.RECORDS,recordings=fresh.RECORDS):
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    results = {key:[] for key in roster(kind)}
    if any((out/(key+ext)).exists() for key in results for ext in (".npz",".json")):
        raise FileExistsError("Use a fresh destination")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for batch in pool.map(work,jobs(kind,records,recordings)):
            for name,run in batch.items():
                results[name].append(run)
            print("Fitted",next(iter(batch)),run[0]["rep"],flush=True)
    _save(out,results,kind)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("family",choices=FAMILIES)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--workers",type=int,default=1)
    cli.add_argument("--records",type=Path,default=measurements.RECORDS)
    cli.add_argument("--recordings",type=Path,default=fresh.RECORDS)
    args = cli.parse_args()
    predict(args.family,args.out,args.workers,args.records,args.recordings)
