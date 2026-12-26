"""Exploratory screen on existing CIFAR caches. No external test data."""
import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from .memory import Affine, Memory, combine, ridge_path, unit

LAM = (100.,10.,1.,.1,.01,.001)
SEED = 829341
MAX_BYTES = 2**20


def choices(x, t, xv, tv, base, seed, full=True):
    """No class labels or test rows in any selection. Return frozen prediction functions."""
    yv = tv.argmax(1)
    options = {}

    def record(name, score, config, size, predict):
        hit = int(np.sum(np.argmax(score,axis=1)==yv))
        key = (hit,-size)
        if name not in options or key > options[name][0]:
            options[name] = (key,config,predict)

    record("identity", base(xv), {}, 0, base)
    mean = (t-base(x)).mean(0)
    record("offset", base(xv)+mean, {}, mean.nbytes, lambda q:base(q)+mean)
    error = None
    zero = Affine(np.zeros_like(base.w),np.zeros_like(base.b))
    for name, anchor in (("direct",zero),("residual",base)):
        for alpha,g,e in ridge_path(x,t,anchor,LAM):
            record(name,g(xv),{"penalty":alpha},g.size,g)
            if name=="residual" and g is options[name][2]:
                error = e
    linear = options["residual"][2]
    center = x.mean(0)
    u, query = unit(x-center), unit(xv-center)
    gram = np.minimum(u@u.T-1., 0)
    sim = np.minimum(query@u.T-1., 0)
    intercept = t.mean(0)
    for gamma in (1.,3.,10.):
        k, kq = np.exp(gamma*gram),np.exp(gamma*sim)
        for decay in (.01,.1,1.,10.):
            a = solve(k+decay*np.eye(len(k)),t-intercept,assume_a="pos")
            def krr(q,alpha=a,scale=gamma):
                return np.exp(scale*np.minimum(unit(q-center)@u.T-1.,0.))@alpha + intercept
            record("krr",kq@a+intercept,{"gamma":gamma,"decay":decay},
                   u.nbytes+a.nbytes+center.nbytes+intercept.nbytes,krr)
    gval = linear(xv)
    for gamma in (10.,30.,60.):
        d = softmax(gamma*sim,axis=1)@error
        for strength in (0.,.5,1.,2.):
            def retrieve(q,scale=gamma,weight=strength):
                return linear(q)+weight*softmax(scale*(unit(q-center)@u.T),axis=1)@error
            record("attention",gval+strength*d,{"gamma":gamma,"weight":strength},
                   linear.size+u.nbytes+error.nbytes+center.nbytes,retrieve)

    counts = (32,128,512) if full else (128,)
    for cells in counts:
        for grouping in ("keys","joint","rivals"):
            # Reuse the partition, varying only the retained rank.
            high = Memory.fit(x,error,linear(x),cells,32,grouping,seed)
            for rank in (8,32):
                m = replace(high,compressed=high.compressed[:,-rank:].copy(),basis=high.basis[-rank:].copy())
                if rank < high.basis.shape[0]:
                    dropped = high.compressed[:,:-rank] @ high.basis[:-rank]
                    m.truncation = high.truncation + np.abs(dropped).max(0)
                for steps in (0,1,2):
                    for gamma in (10.,30.,60.):
                        lookup = m.evaluate(xv,gamma,steps)
                        for weight in (.5,1.,2.):
                            for guard in (0.,1.):
                                val = combine(gval,lookup,weight,guard)
                                size = linear.size+m.size
                                config = dict(cells=cells,rank=rank,grouping=grouping,steps=steps,
                                              gamma=gamma,weight=weight,guard=guard)
                                def apply(q,mem=m,j=steps,b=gamma,r=weight,h=guard):
                                    return combine(linear(q),mem.evaluate(q,b,j),r,h)
                                name = "compact" if size <= MAX_BYTES else "large"
                                record(f"{name}_{steps}",val,config,size,apply)
                                record(f"cells_{cells}_{grouping}_{rank}",val,config,size,apply)
    return options


def compare(first, second, y, seed):
    d = (first==y).astype(int)-(second==y)
    counts = np.bincount(d+1,minlength=3)
    sample = np.random.default_rng(seed).multinomial(len(y),counts/len(y),size=10000)
    return dict(delta_pp=100*d.mean(),ci95_pp=np.percentile(
        100*(sample[:,2]-sample[:,0])/len(y),[2.5,97.5]).tolist(),
        changed=int((first!=second).sum()),wins=int(counts[2]),losses=int(counts[0]))


def report(options, q, clean, labels, seed, archive=None):
    pred = {}
    rows = {}
    for key, ((hits,negative_size),config,method) in options.items():
        pred[key] = method(q).argmax(1)
        clean_pred = method(clean).argmax(1)
        if archive is not None:
            archive[key] = np.stack((pred[key], clean_pred)).astype(np.uint8)
        rows[key] = dict(validation_hits=hits,bytes=-negative_size,config=config,
                         accuracy=float((pred[key]==labels).mean()),
                         clean_accuracy=float((clean_pred==labels).mean()),
                         test_hash=sha256(pred[key].astype("<i8").tobytes()).hexdigest())
    challengers = ["identity","offset","direct","residual","krr","attention"]
    best = max(challengers,key=lambda k:options[k][0])
    pairs = {(f"compact_{i}",b) for i in range(3) for b in (best,"residual","krr","attention")}
    pairs.update([("compact_2","compact_1"),("compact_1","compact_0"),("compact_2","compact_0")])
    return dict(competitor=best,methods=rows,contrasts={
        a+"-"+b:compare(pred[a],pred[b],labels,seed) for a,b in sorted(pairs)})


def run(root,output):
    inputs = {}
    def load(p):
        p = root/p
        with p.open("rb") as f:
            import hashlib
            inputs[p.relative_to(root).as_posix()] = hashlib.file_digest(f,"sha256").hexdigest()
        return np.load(p,mmap_mode="r")
    split = load("score_cifar_shift/split.npz")
    rng = np.random.default_rng(SEED)
    train = rng.permutation(split["calibration_fit"])[:1024]
    val = rng.permutation(split["calibration_validation"])[:256]
    test = split["evaluation"]
    assert len(np.unique(np.r_[train,val,test]))==1024+256+5000
    labels = load("features/labels/c100_test_y.npy")
    archive = dict(train=train, val=val, test=test, labels=labels[test].astype(np.uint8))
    out = dict(status="CIFAR development only",seed=SEED,inputs=inputs,
               training=len(train),validation=len(val),test=len(test),results={})
    for enc in ("dinov2_s","clip_b16"):
        head = load(f"certified_cifar/{enc}/head.npz")
        w,b,mu,sd = [head[k].astype(float) for k in ("weight","bias","center","scale")]
        raw = Affine((w-w.mean(0)).T,b-b.mean())
        clean = (load(f"features/{enc}/c100_test.npy")-mu)/sd
        target = raw(clean)
        for channel in ("gaussian_blur","speckle_noise"):
            changed = (load(f"features/{enc}/c100c/{channel}.npy")[3].astype(float)-mu)/sd
            for kind in ("feature","score"):
                if kind=="feature":
                    x, normal, base = changed,clean,raw
                else:
                    x, normal = raw(changed),target
                    base = Affine(np.eye(w.shape[0]),np.zeros(len(w)))
                models = choices(x[train],target[train],x[val],target[val],base,SEED)
                key = f"{enc}/{channel}/{kind}"
                predictions = {}
                stats = report(models,x[test],normal[test],labels[test],SEED,predictions)
                archive.update({key+"/"+k:v for k,v in predictions.items()})
                out["results"][key] = stats
                print(key,stats["competitor"],{k:round(100*v["accuracy"],2) for k,v in
                      stats["methods"].items() if not k.startswith("cells_")},flush=True)
    prediction_file = output.with_suffix(".npz")
    np.savez_compressed(prediction_file, **archive)
    out["predictions_sha256"] = sha256(prediction_file.read_bytes()).hexdigest()
    output.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n",encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,default=Path(".research/q1"))
    cli.add_argument("--output",type=Path,required=True)
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        run(args.root,args.output)
