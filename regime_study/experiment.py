"""Frozen label-free prediction stage. Run from repository root with -m."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import pickle
from time import perf_counter
import numpy as np
from threadpoolctl import threadpool_limits

from drift_study.controls import fit_controls
from gdm_estimators import adaptive as ar
from gdm_estimators.regime import DictionaryExpert, LinearExpert, RegimeScoreRepair, _remix
from . import sources as src, channels as ch

BASE = Path(__file__).parent
OUTPUT = BASE/"results"
INPUTS = (
    "pyproject.toml","uv.lock","gdm_estimators/__init__.py",
    "gdm_estimators/repair.py","gdm_estimators/assignment.py",
    "gdm_estimators/adaptive.py","gdm_estimators/regime.py",
    "drift_study/controls.py","regime_study/__init__.py","regime_study/sources.py",
    "regime_study/channels.py","regime_study/experiment.py","regime_study/audit.py",
    "regime_study/PROTOCOL.md","regime_study/SOURCES.md",
)
ACTIONS = RegimeScoreRepair.names
FIXED = ACTIONS+("full_inverse","step1","step2","step3","full_context","full_linear",
                 "sparse","neural")
GATES = ("single","nearest","energy","regression","history","changing","router")
METHODS = FIXED+("selected",)+GATES
CELLS = tuple((s,h) for s in src.SOURCES for h in src.HEADS)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def save(path,data):
    with path.open("x", encoding="utf-8",newline="\n") as f:
        json.dump(data,f,sort_keys=True,allow_nan=False,indent=2)
        f.write("\n")


def digest(path):
    data = path.read_bytes()
    if path.suffix!=".npz":
        data = data.replace(b"\r\n",b"\n")
    return sha256(data).hexdigest()


def lock(root,create=False):
    doc = dict(inputs={k:digest(BASE.parent/k) for k in INPUTS},
               methods=METHODS,modes=ch.MODES,source_scores={s+"_"+h:src.DIGESTS[s,h] for s,h in CELLS})
    file = root/"lock.json"
    if create:
        root.mkdir(exist_ok=True,parents=True)
        save(file,doc)
    require(json.loads(file.read_text())==json.loads(json.dumps(doc)),"Specification changed")
    return digest(file)


def seal(root,create=False):
    doc = dict(protocol=lock(root),decisions={s+"_"+h:digest(root/f"{s}_{h}.npz") for s,h in CELLS})
    path = root/"decisions.json"
    if create:
        save(path,doc)
    require(json.loads(path.read_text())==doc,"Frozen predictions changed")
    return digest(path)


def fit_all(x,z,xv,zv,seed):
    validation = (xv,zv)
    m = RegimeScoreRepair(random_state=seed).fit(x,z,validation=validation)
    other = [DictionaryExpert(steps=v,random_state=seed).fit(x,z,validation=validation)
             for v in ("inverse",1,2,3)]
    other.extend([ar.AdaptiveScoreRepair(pursuit=False,random_state=seed).fit(
        x,z,validation=validation),LinearExpert().fit(x,z)])
    controls = fit_controls(x,z,xv,zv,other[0].context_.bank,seed)
    other.extend([controls["sparse"], controls["neural"]])
    return m,other


def fixed(m,other,x):
    return np.column_stack([m.decisions(x)]+[v.transform(x).argmax(1) for v in other])


def prepare_gates(m,other,xv,zv):
    """Fixed comparator on the 50/50 nominal + rotated calibration proxy.
    The gain regression has one bounded feature vector per validation row.
    """
    virtual = _remix(xv,zv,m.inverse_,m.random_state)
    x = virtual.reshape(-1,xv.shape[1])
    y = np.tile(zv.argmax(1),len(virtual))
    hits = (fixed(m,other,x)==y[:,None]).astype(float)
    pay = hits[:,:len(ACTIONS)]-hits[:,:1]
    bank = hits.reshape(len(virtual),len(xv),-1)
    np.testing.assert_array_equal(m.router_.gains_,pay.reshape(
        len(virtual),len(xv),-1).mean(1))
    score = bank[[0,3]].mean((0,1))
    features = m.signature(x)
    mean = features.mean(0)
    centered = features-mean
    beta = np.linalg.solve(centered.T@centered+np.eye(len(mean)),centered.T@pay)
    return score,(pay.mean(0)-mean@beta,beta)


def policies(m,blocks,reg,other_modes):
    """One action per row and method. Previous observations never reuse current IDs."""
    r = m.router_
    best = r.gains_.argmax(1)
    hist = 0
    result = []
    # Signature column 13 = fraction of raw energy in the largest two entries.
    energy = r.signatures_[[0,3],13]
    for i,window in enumerate(blocks):
        f = m.signature(window)
        route = r.route(f)
        single = r._route(f).action
        nearest = best[route.distance.argmin(1)]
        loo = (f.sum(0)-f)/(len(f)-1)
        matched = np.abs(loo[:,13,None]-energy).argmin(1)
        threshold = best[np.where(matched==0,0,3)]
        ridge = (reg[0]+loo@reg[1]).argmax(1)
        prev = np.full(len(f),hist)
        if i and other_modes is not None:
            old = m.signature(other_modes[i-1])
            switched = np.full(len(f),r.route_history(old).action[0])
        else:
            switched = prev
        result.append(np.column_stack((single,nearest,threshold,ridge,prev,switched,route.action)))
        hist = r.route_history(f).action[0]
    return np.vstack(result)


def job(key):
    s,h,j = key
    with threadpool_limits(limits=1):
        batch = src.load(s,h)
        z,q = batch["z_cal"][j],batch["z_test"][j]
        seed = ch.SEEDS[j]+1009*src.SOURCES.index(s)
        x,modes = ch.simulate(z,q,seed)
        t = perf_counter()
        m,other = fit_all(x[:ch.FIT],z[:ch.FIT],x[ch.FIT:],z[ch.FIT:],seed+10_000_019)
        fitted = perf_counter()-t
        score,reg = prepare_gates(m,other,x[ch.FIT:],z[ch.FIT:])
        choice = score.argmax()
        blocks = {k:v.reshape(-1,ch.WIDTH,v.shape[1]) for k,v in modes.items()}
        out,act,times = [],[],[]
        for name,v in modes.items():
            w = blocks[name]
            previous = blocks[ch.PRIMARY[1-ch.PRIMARY.index(name)]] if name in ch.PRIMARY else None
            a = policies(m,w,reg,previous)
            pred = fixed(m,other,v)
            chosen = np.take_along_axis(pred,a,axis=1)
            full = np.column_stack((pred,pred[:,choice],chosen))
            for i,b in enumerate(w):
                start = perf_counter()
                restored,route = m.restore(b,output_dtype=np.float32)
                times.append(perf_counter()-start)
                sl = slice(i*ch.WIDTH,(i+1)*ch.WIDTH)
                np.testing.assert_array_equal(route.action,a[sl,-1])
                np.testing.assert_array_equal(restored.argmax(1),full[sl,-1])
                if name=="clean":
                    np.testing.assert_array_equal(restored,b)
            act.append(a)
            out.append(full)
        size = np.array([len(pickle.dumps(p,protocol=5)) for p in (m,*m.experts_,*other)])
        require(size.max()<=2*1024**2,"Model exceeds 2 MiB")
        data = dict(ids=batch["ids"][j],pred=np.array(out,"u1"),action=np.array(act,"u1"),
                    validation=score,gains=m.router_.gains_,signatures=m.router_.signatures_,
                    teacher=q.argmax(1).astype("u1"),bytes=size)
        timing = dict(cell=f"{s}_{h}",rep=j,fit_all_s=fitted,
                      router_window_ms=(1000*np.array(times)).tolist())
    return data,timing


def predict(root,workers):
    lock(root)
    require(not (root/"decisions.json").exists(),"Already locked")
    jobs = [(s,h,j) for s,h in CELLS for j in range(src.REPS)]
    outputs = {k:[] for k in CELLS}
    timings = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for (s,h,j),(data,timing) in zip(jobs,pool.map(job,jobs),strict=True):
            outputs[s,h].append(data)
            timings.append(timing)
            print(s,h,j,round(timing["fit_all_s"],2),flush=True)
    for (s,h),runs in outputs.items():
        with (root/f"{s}_{h}.npz").open("xb") as f:
            np.savez_compressed(f,**{k:np.stack([r[k] for r in runs]) for k in runs[0]})
    save(root/"timing.json",timings)
    print("Predictions",seal(root,True))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("step",choices=("lock","predict","verify"))
    cli.add_argument("--root",type=Path,default=OUTPUT)
    cli.add_argument("--workers",type=int,default=3)
    args = cli.parse_args()
    if args.step=="lock":
        print(lock(args.root,True))
    elif args.step=="predict":
        predict(args.root,args.workers)
    else:
        print(seal(args.root))
