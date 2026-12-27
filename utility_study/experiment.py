"""Generate and repeat unlabelled decisions for 24 policies before the label join."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from drift_study import experiment as old, lock
from gdm_estimators import utility as u
from physical_study.audit import _equal, _require
from physical_study.common import feature_digest
from . import design as d, inputs, meter, routing, training as t

OUTPUT = t.BASE/"decisions"
PRIMARY = "active"+str(d.PRICES.index(d.PRIMARY))


def roster():
    return {f"{s}_{k}":(s,k) for s in d.TASKS
            for k in d.PANELS+(("meter",) if s in d.PHYSICAL else ())}


def jobs(records):
    for s in d.TASKS:
        src = inputs.data(s)
        for i in range(5):
            yield s+"_sim",i,{k:src[k][i] for k in ("cal","query","ids")}
    for s in d.PHYSICAL:
        for i,row in enumerate(meter.runs(s,records)):
            yield s+"_meter",i,row


def build(job):
    tag,i,row = job
    s,kind = tag.split("_")
    if kind=="sim":
        _require(set(row)=={"cal","query","ids"},"Unexpected simulation field")
        z = row["cal"]
        cal,_ = d.calibration(z,s,i,False)
        panels = d.panels(z,row["query"],s,i,False)
        return cal,z,panels
    _require(set(row)=={"z","x","probe_x","probe_z","states","ids","rep","metadata"},
             "Unexpected recording field")
    cal,z,p = t.measurement(row)
    return cal,z,dict(meter=p)


def _forecasts(policy, free, paid):
    gains = np.array([[policy.forecast_actions(f,b,p[j-1] if b else None)
                      for j,b in enumerate(d.BUDGETS)] for f,p in zip(free,paid,strict=True)])
    values = np.stack([policy.forecast_budgets(f) for f in free])
    return dict(gains=gains,values=values,average=policy.average_budget_gain_,
                mean_gain=np.tile(policy.average_action_gain_,(d.W,1)))


def _controls(channel,p):
    x,z = p["probe_x"],p["probe_z"]
    rms = np.stack([np.median(np.sqrt(np.mean((x[:,:b]-z[:,:b])**2,axis=2)),axis=1)
                    for b in d.BUDGETS[1:]],axis=1)
    scores = np.stack(old._models(channel,x.reshape(-1,x.shape[-1])),axis=1)
    scores = scores.reshape(d.W,8,3,-1)
    mae = np.stack([np.abs(scores[:,:b]-z[:,:b,None]).mean(axis=(1,3)) for b in (1,8)],axis=1)
    hits = np.stack([(scores[:,:b].argmax(3)==z[:,:b,None].argmax(3)).sum(1)
                     for b in (1,8)],axis=1)
    return dict(rms=rms,coupled=np.array([channel.has_coupling_]),mae=mae,hits=hits)


def _live(policy,channel,p):
    """Run the public API before even computing the unused counterfactual features."""
    responses,decisions = [],[]
    for w,q in enumerate(p["query"]):
        calls = []
        def request(b):
            _require(not calls and b in d.BUDGETS[1:],"Multiple or invalid purchases")
            calls.append(b)
            return p["probe_x"][w,:b].copy(),p["probe_z"][w,:b].copy()
        scores,r = policy.recover(channel,q.copy(),request,price=d.PRIMARY)
        _require(calls==([r.probes] if r.probes else []),"Unaccounted probe request")
        responses.append(scores)
        decisions.append(r)
    return np.stack(responses),decisions


def evaluate(policy,channel,p,ids):
    live,answers = _live(policy,channel,p)
    x = p["query"]
    free,paid,pred = u.history(channel,x,p["probe_x"],p["probe_z"])
    a = dict(free=free,paid=paid,pred=pred.astype("u1"),states=p["states"],
             ids=ids.reshape(d.W,-1),live=live.argmax(axis=2).astype("u1"),
             **_forecasts(policy,free,paid),**_controls(channel,p))
    a.update(routing.routes(a))
    for w,r in enumerate(answers):
        idx = d.BUDGETS.index(r.probes)
        _require(r.probes==a["cost/"+PRIMARY][w] and u.MODES.index(r.mode)==a["mode/"+PRIMARY][w]
                 and np.array_equal(r.action_gains,a["gains"][w,idx])
                 and np.array_equal(r.budget_gains,a["values"][w])
                 and np.array_equal(a["live"][w],pred[w,u.MODES.index(r.mode)]),
                 "Live and offline routing diverged")
        for b in (1,8):
            mode = channel.inspect(p["probe_x"][w,:b],p["probe_z"][w,:b]).mode
            _require(u.MODES.index(mode)==a["mode/v2_"+str(b)][w],"V2 decision mismatch")
    return a,feature_digest(live)


def _work(item):
    job,policy = item
    tag,i,row = job
    s,kind = tag.split("_")
    with threadpool_limits(limits=1):
        cal,z,panels = build(job)
        seed = (d.SEEDS if kind=="sim" else meter.SEEDS)[i]
        channel = t.fit_channel(cal,z,seed)
        base = dict(rep=i,seed=seed,source=s,calibration=feature_digest(cal),
                    reference=feature_digest(z),coupled=channel.full_.n_coupled_,
                    bank=feature_digest(channel.full_.context_.bank),
                    channel_bytes=channel.parameter_bytes_)
        if kind=="meter":
            base["record"] = row["metadata"]["sha256"]
        result = {}
        for k,p in panels.items():
            a,sha = evaluate(policy,channel,p,row["ids"])
            result[s+"_"+k] = a,dict(base,panel=k,inputs=t._log(p),restored=sha)
        return result


def trained():
    models = {tag:t.train(tag) for tag in t.TAGS}
    _equal([t.record(k,v) for k,v in models.items()],lock.read(t.TRAIN/"models.json"),"Frozen fits")
    return models


def run(records=meter.RECORDS,folder=OUTPUT,workers=1,write=False):
    if write:
        folder.mkdir(exist_ok=False)
    models = trained()
    groups = {k:[] for k in roster()}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for batch in pool.map(_work, ((job,models[job[0]]) for job in jobs(records))):
            for tag,result in batch.items():
                groups[tag].append(result)
            print("Computed",next(iter(batch)),result[1]["rep"],flush=True)
    for tag,group in groups.items():
        (old._save if write else old._compare)(folder,tag,group)
    print("Saved" if write else "Reproduced",len(groups),"panels")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records",type=Path,default=meter.RECORDS)
    cli.add_argument("--workers",type=int,default=1)
    cli.add_argument("--write",action="store_true")
    run(**vars(cli.parse_args()))
