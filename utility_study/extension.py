"""Prospective follow-up on disjoint K49 images. Forecast and replay without test targets."""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from threadpoolctl import threadpool_limits

from drift_study import lock, experiment as old, streams
from gdm_estimators import utility as u
from physical_study.audit import _equal, _require
from physical_study.common import feature_digest, digest
from . import audit, design as d, experiment as ex, inputs, training as t
from . import extension_controls as controls, extension_source as source

R = source.REPS
ROOT = t.BASE/"extension_decisions"
TAG = "followup"
CHEAP = 1/16
ACTIVE = "active"+str(d.PRICES.index(CHEAP))
CONTROLS = ("stump","ridge","direct")


def stream(cal, query, i):
    _require(0<=i<R and cal.shape==(1280,49) and query.shape==(1024,49), "Follow-up inputs")
    def rng(stage):
        return np.random.default_rng([1040371,i,stage])
    bank = streams.wiring(49,rng(0))
    xcal = streams._events(cal,bank,rng(1))
    alt = streams.rewire(bank,rng(2))
    pz = cal[rng(3).permutation(d.FIT)[:128].reshape(d.W,8)]
    states = rng(4).permutation(np.repeat(np.arange(5,dtype="u1"),[8,2,2,2,2]))
    clean = np.concatenate((query.reshape(d.W,d.N,49),pz),axis=1)
    def impulse(basis):
        return streams._events(clean.reshape(-1,49),basis,rng(5)).reshape(clean.shape)
    noise = rng(6).normal(size=clean.shape)
    def dense(scale):
        return (clean+scale*noise).astype("f2").astype("f8")
    coded = np.stack((impulse(bank),impulse(alt),impulse(np.eye(49)),dense(.5),dense(.05)))
    x = coded[states,np.arange(d.W)]
    return xcal,dict(query=x[:,:d.N],probe_x=x[:,d.N:],probe_z=pz,states=states)


def _live(policy,channel,p):
    scores,decisions = [],[]
    for w,q in enumerate(p["query"]):
        calls = []
        def request(b):
            _require(not calls and b in d.BUDGETS[1:],"Invalid follow-up request")
            calls.append(b)
            return p["probe_x"][w,:b].copy(),p["probe_z"][w,:b].copy()
        fixed,decision = policy.recover(channel,q.copy(),request,price=CHEAP)
        _require(calls==([decision.probes] if decision.probes else []),"Incorrect charge")
        decisions.append(decision)
        scores.append(fixed)
    return np.stack(scores),decisions


def _work(item):
    i,z,q,ids,model,competitors = item
    with threadpool_limits(limits=1):
        x,p = stream(z,q,i)
        channel = t.fit_channel(x,z,1044901+i)
        live,decisions = _live(model,channel,p)
        a,sha = ex.evaluate(model,channel,p,ids)
        a["cheap"] = live.argmax(axis=2).astype("u1")
        for w,r in enumerate(decisions):
            b = d.BUDGETS.index(r.probes)
            _require(r.probes==a["cost/"+ACTIVE][w] and u.MODES.index(r.mode)==a["mode/"+ACTIVE][w]
                     and np.array_equal(a["cheap"][w],a["pred"][w,u.MODES.index(r.mode)])
                     and np.array_equal(r.action_gains,a["gains"][w,b])
                     and np.array_equal(r.budget_gains,a["values"][w]),"Cheap live route mismatch")
        for key,m in controls.predict(competitors,a["free"]).items():
            a["mode/"+key] = m
            a["cost/"+key] = np.zeros(d.W,dtype="u1")
        return a,dict(rep=i,seed=1044901+i,cal_group=i%5,inputs=t._log(p),restored=sha,
                      cheap_restored=feature_digest(live),reference=feature_digest(z),
                      calibration=feature_digest(x),coupled=channel.full_.n_coupled_,
                      bank=feature_digest(channel.full_.context_.bank))


def trained():
    model = t.train("k49_sim")
    _equal(t.record("k49_sim",model), lock.read(t.TRAIN/"models.json")[t.TAGS.index("k49_sim")],
           "Changed policy")
    return model,controls.fit()


def read_source(check_source=False,root=ROOT):
    with np.load(root/"inputs.npz",allow_pickle=False) as f:
        _require(sorted(f.files)==["hashes","ids","query"],"Unexpected source fields")
        out = dict(f)
    first = inputs.data("k49")
    q,h,ids = out["query"],out["hashes"],out["ids"]
    _require(ids.shape==h.shape==(R,1024) and h.dtype==np.dtype("S64")
             and np.unique(np.concatenate([h,first["hashes"]])).size==(R+5)*1024,
             "Duplicate or missing pixels")
    inputs._disjoint(first["ids"],ids)
    _require(q.shape==(R,1024,49) and q.dtype==np.float64 and np.max(abs(q.mean(2)))<1e-10
             and np.max(abs((q*q).mean(2)-1))<1e-10,"Nonstandard heads")
    if check_source:
        new = source.build()
        _require(out.keys()==new.keys() and all(v.dtype==new[k].dtype and
                 np.array_equal(v,new[k]) for k,v in out.items()), "Different source")
    return first["cal"],out


def _hashes(competitors,root):
    return dict(training=audit.files(t.TRAIN,t.TAGS,("models.json",)),
                data={"inputs.npz":digest(root/"inputs.npz"),TAG+".npz":digest(root/(TAG+".npz")),
                      TAG+".json":lock.checksum(root/(TAG+".json"))},
                stump=controls.stump(competitors))


def verify(check_source=False,root=ROOT):
    model,competitors = trained()
    _equal(lock.read(root/"lock.json"),_hashes(competitors,root),"Follow-up binding")
    cal,src = read_source(check_source,root)
    data,runs = old.read(root,TAG)
    _require(len(runs)==R and all(len(v)==R for v in data.values()),"Missing follow-up")
    for i,info in enumerate(runs):
        a = {k:v[i] for k,v in data.items()}
        _require(info["rep"]==i and info["cal_group"]==i%5 and info["seed"]==1044901+i
                 and np.array_equal(a["ids"],src["ids"][i].reshape(d.W,d.N)), "Follow-up ID")
        z = cal[i%5]
        x,p = stream(z,src["query"][i],i)
        audit._replay(a,info,(x,z,dict(main=p)),"main")
        audit._forecasts(a,model)
        expected = controls.predict(competitors,a["free"])
        for name in CONTROLS:
            m,c = a.pop("mode/"+name),a.pop("cost/"+name)
            _require(m.dtype==c.dtype==np.uint8 and c.shape==(d.W,) and not c.any()
                     and np.array_equal(m,expected[name]),"Wrong historical control")
        deployed = a["pred"][np.arange(d.W),a["mode/"+ACTIVE]]
        cheap = a.pop("cheap")
        _require(cheap.dtype==np.uint8 and np.array_equal(cheap,deployed),"Wrong cheap deployment")
        audit.check_routes(a,d.N,49)
    return data,src


def run(workers=1,write=False,check_source=False):
    with threadpool_limits(limits=1):
        if write:
            ROOT.mkdir(exist_ok=False)
            with (ROOT/"inputs.npz").open("xb") as f:
                np.savez_compressed(f,**source.build())
        cal,src = read_source(check_source)
        model,competitors = trained()
        items = ((i,cal[i%5],src["query"][i],src["ids"][i],model,competitors) for i in range(R))
        outputs = []
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for a,info in pool.map(_work,items):
                outputs.append((a,info))
                print("Computed",info["rep"],flush=True)
        if write:
            path = ROOT/(TAG+".npz")
            with path.open("xb") as f:
                np.savez_compressed(f,**{k:np.stack([a[k] for a,_ in outputs]) for k in outputs[0][0]})
            lock.write_json(path.with_suffix(".json"),
                            dict(tag=TAG,sha256=digest(path),runs=[r for _,r in outputs]))
            lock.write_json(ROOT/"lock.json",_hashes(competitors,ROOT))
        old._compare(ROOT,TAG,outputs)
        verify()
        print("Verified",R,"follow-up fits and deployments")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers",type=int,default=1)
    cli.add_argument("--write",action="store_true")
    cli.add_argument("--check-source",action="store_true")
    run(**vars(cli.parse_args()))
