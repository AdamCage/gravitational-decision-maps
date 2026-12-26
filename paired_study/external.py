"""Frozen score-channel comparison. Publish the exact protocol before evaluating external data."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import psutil
from threadpoolctl import threadpool_limits

from .channels import observe,templates
from .controls import LIMIT,train
from .profiles import standardize
from .runtime import benchmark

SEEDS = (398111,398137,398171,398191,398213)
SPLIT = 220399
RESAMPLE = 711111
STRESS = ("clean","coarse","double","redrawn","white")


def inputs(data):
    a,b = data["x_train"],data["x_test"]
    h = np.r_[data["sha_train"],data["sha_test"]]
    if len(h)!=len(a)+len(b) or len(np.unique(h))!=len(h):
        raise ValueError("Nonunique or missing content hashes")
    if len(a)<=len(SEEDS)*1280 or len(b)<512:
        raise ValueError("Insufficient independent rows")
    rng = np.random.default_rng(SPLIT)
    order = rng.permutation(len(a))
    blocks = order[:len(SEEDS)*1280].reshape(len(SEEDS),1280)
    head = order[len(SEEDS)*1280:]
    target = data["y_train"][head]
    d = int(target.max())+1
    if not np.array_equal(np.unique(target),np.arange(d)):
        raise ValueError("Missing classes in the source head")
    u = a[head].astype(float)
    mean,sd = u.mean(0),np.maximum(u.std(0),1e-6)
    u = (u-mean)/sd
    labels = np.eye(d)[target]
    # Fit an intercept with a fixed mean-loss penalty. Only source labels enter.
    center=labels.mean(0)
    w = np.linalg.solve(u.T@u+.01*len(u)*np.eye(u.shape[1]),u.T@(labels-center))
    def scores(x):
        return standardize(((x-mean)/sd)@w+center)
    return blocks, [scores(a[idx]) for idx in blocks], scores(b)


def classify(entry,x):
    return np.concatenate([entry.predict(x[i:i+512]).argmax(1)
                           for i in range(0,len(x),512)]).astype(np.uint8)


def contrast(p,q,y):
    """Fixed class proportions. Resample image IDs, keeping all five runs together."""
    diff = (p==y).astype(int)-(q==y)
    count = diff.sum(0)
    r = len(p)
    rng = np.random.default_rng(RESAMPLE)
    sample = np.zeros(10000,dtype=np.int64)
    for label in np.unique(y):
        a = count[y==label]
        weights = np.bincount(a+r,minlength=2*r+1)
        draws = rng.multinomial(len(a),weights/len(a),size=len(sample))
        sample += draws@np.arange(-r,r+1)
    return dict(delta_pp=100*diff.mean(),ci95_pp=np.percentile(
        100*sample/(r*len(y)),[2.5,97.5]).tolist(),
        by_seed_pp=(100*diff.mean(1)).tolist(),wins=int((diff>0).sum()),losses=int((diff<0).sum()))


def summary(archive,runs):
    y = archive["labels"]
    methods = list(runs[0]["methods"])+["selected"]
    contrasts = {name:contrast(archive["profile"],archive[name],y)
                 for name in methods if name!="profile"}
    acc = {name:float((v==y).mean()) for name,v in archive.items()
           if name not in ("labels","blocks","test_hashes") and not name.startswith("validation/")}
    ratio = {n:float(np.median([run["timing"]["batches"][n]["ratio"] for run in runs]))
             for n in ("1","32","512")}
    clean_loss = 100*(acc["clean/identity"]-acc["clean/profile"])
    comp = contrasts["selected"]
    n = archive["profile"].size
    lost = int((archive["clean/identity"]==y).sum()-(archive["clean/profile"]==y).sum())
    gate = dict(accuracy=bool(100*(comp["wins"]-comp["losses"])>=n and comp["ci95_pp"][0]>0),
                clean=bool(1000*lost<=3*n),latency=bool(max(ratio.values())<=1.25),
                memory=all(max(run["methods"]["profile"]["bytes"],
                               run["timing"]["compiled_parameter_bytes"]["profile"])<=LIMIT
                           for run in runs))
    return dict(accuracy=acc,contrasts=contrasts,median_p95_ratio=ratio,clean_loss_pp=clean_loss,
                gate=gate,passed=all(gate.values()))


def evaluate(data):
    start = perf_counter()
    blocks,t,query = inputs(data)
    head_seconds = perf_counter()-start
    d = query.shape[1]
    if d>255:
        raise ValueError("Archive expects class indices below 256")
    runs,decisions=[],{}
    for seed,teacher in zip(SEEDS,t,strict=True):
        bank = templates(d,seed)
        pairs = observe(teacher,bank,seed+1000)
        methods,best,seconds = train(pairs[:1024],teacher[:1024],pairs[1024:],teacher[1024:],seed)
        if max(methods["profile"].size,methods[best].size)>LIMIT:
            raise ValueError("Budget exceeded")
        x = observe(query,bank,seed+2000)
        pred = {name:classify(entry,x) for name,entry in methods.items()}
        pred["selected"]=pred[best]
        pred["validation/teacher"]=teacher[1024:].argmax(1).astype(np.uint8)
        for name,entry in methods.items():
            pred["validation/"+name]=classify(entry,pairs[1024:])
        timing = benchmark(methods,best,x,pred,seed+3000)
        for channel in STRESS:
            if channel=="redrawn":
                z = observe(query,templates(d,seed+4000),seed+2000)
            else:
                z = observe(query,bank,seed+2000,channel)
            for name in ("identity","profile","selected"):
                pred[channel+"/"+name] = classify(methods[best if name=="selected" else name],z)
        for name,value in pred.items():
            decisions.setdefault(name,[]).append(value)
        table = {name:dict(bytes=v.size,config=v.config,hits=v.hits) for name,v in methods.items()}
        runs.append(dict(seed=seed,selected=best,methods=table,fit_seconds=seconds,timing=timing))
        print("Completed calibration and predictions",seed,flush=True)
    # No held-out labels accessed above.
    archive = {name:np.stack(values) for name,values in decisions.items()}
    archive.update(labels=data["y_test"].astype(np.uint8),blocks=blocks,test_hashes=data["sha_test"])
    if archive["labels"].shape!=(len(query),) or archive["labels"].max()>=d:
        raise ValueError("Invalid labels")
    report = dict(classes=d,queries=len(query),training_rows=len(data["y_train"]),head_seconds=head_seconds,runs=runs,
                  summary=summary(archive,runs))
    return archive,report


def run(source,folder,output,cpu):
    process = psutil.Process()
    process.cpu_affinity([cpu])
    path = folder/(source+".npz")
    output.mkdir(parents=True,exist_ok=True)
    receipt = output/(source+".json")
    decisions = output/(source+".npz")
    if receipt.exists() or decisions.exists():
        raise FileExistsError("Use a new output directory")
    with np.load(path,allow_pickle=False) as data,threadpool_limits(limits=1):
        archive,report = evaluate(data)
    np.savez_compressed(decisions,**archive)
    import numba,scipy,sklearn
    report.update(source=source,archive_sha256=sha256(decisions.read_bytes()).hexdigest(),
                  input_sha256=sha256(path.read_bytes()).hexdigest(),cpu=cpu,
                  versions=dict(python=platform.python_version(),numpy=np.__version__,numba=numba.__version__,
                                scipy=scipy.__version__,sklearn=sklearn.__version__,host=platform.platform()))
    receipt.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(source,report["summary"]["contrasts"]["selected"],report["summary"]["gate"])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source",choices=("food","letters","fixture"),required=True)
    cli.add_argument("--folder",type=Path,default=Path(".research/paired/features"))
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--cpu",type=int,default=12)
    args=cli.parse_args()
    run(args.source,args.folder,args.output,args.cpu)
