"""Post-lock label join, arithmetic and integrity checks, offline by default."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.stats import t
from .experiment import (ch,src,OUTPUT,METHODS,ACTIONS,GATES,FIXED,CELLS,
                         require,seal,digest,save)


def validate(d,s):
    r,n,k = src.REPS,src.QUERY[s],src.CLASSES[s]
    p,a = d["pred"],d["action"]
    require(p.shape==(r,len(ch.MODES),n,len(METHODS)) and
            p.dtype==np.uint8 and p.max()<k,"Invalid predictions")
    require(a.shape==p.shape[:-1]+(len(GATES),) and
            a.dtype==np.uint8 and a.max()<len(ACTIONS),"Invalid gate actions")
    require(d["teacher"].shape==(r,n) and d["teacher"].max()<k and
            d["ids"].shape==(r,n) and len(np.unique(d["ids"]))==r*n,"Row IDs or teachers")
    for key,shape in (("validation",(r,len(FIXED))),("gains",(r,6,len(ACTIONS))),
                      ("signatures",(r,6,24)),("bytes",(r,len(FIXED)))):
        require(d[key].shape==shape and np.isfinite(d[key]).all(),key)
    require(d["bytes"].max()<=2*1024**2,"Oversize model")
    np.testing.assert_array_equal(p[..., -len(GATES):],np.take_along_axis(p,a,axis=-1))
    idx = d["validation"].argmax(1)
    for i,j in enumerate(idx):
        np.testing.assert_array_equal(p[i,:,:,METHODS.index("selected")],p[i,:,:,j])
    clean = p[:,ch.MODES.index("clean")]
    np.testing.assert_array_equal(clean[...,0],clean[...,-1])


def labels(root,online=False):
    """Reconstructing targets is always preceded by code and decision verification."""
    code = seal(root)
    file = root/"labels.npz"
    if online:
        targets = {}
        for s in src.SOURCES:
            for h in src.HEADS:
                d = src.load(s,h)
                with np.load(root/f"{s}_{h}.npz") as r:
                    validate(r,s)
                    np.testing.assert_array_equal(r["ids"],d["ids"])
                    np.testing.assert_array_equal(r["teacher"],d["z_test"].argmax(-1))
                targets[s+"_ids"] = d["ids"]
            targets[s] = src.labels(s).astype("u1")
        if not file.exists():
            with file.open("xb") as f:
                np.savez_compressed(f,**targets)
            save(root/"joined.json",dict(decisions=code,labels=digest(file)))
        with np.load(file) as check:
            for k,v in targets.items():
                np.testing.assert_array_equal(v,check[k])
    doc = json.loads((root/"joined.json").read_text())
    require(doc==dict(decisions=code,labels=digest(file)),"Label or decision file changed")
    with np.load(file) as f:
        return dict(f)


def interval(v):
    require(v.shape==(src.REPS,),"The unit must be one calibration block")
    center = float(v.mean())
    radius = float(v.std(ddof=1)*t.ppf(.975,len(v)-1)/np.sqrt(len(v)))
    loo = (v.sum()-v)/(len(v)-1)
    return dict(mean=center,low=center-radius,high=center+radius,replicates=v.tolist(),
                omit_min=float(min(loo)),omit_max=float(max(loo)))


def panel(pred,truth,teacher):
    y = truth[:,None,:,None]
    teach = teacher[:,None,:,None]
    hits = pred==y
    agree = pred==teach
    by = hits.mean((1,2))*100
    acc = by.mean(0)
    scores = {}
    for j,key in enumerate(METHODS):
        scores[key] = dict(accuracy=float(acc[j]),teacher=float(100*agree[...,j].mean()),
                           contrast=interval(by[:,-1]-by[:,j]),
                           q=float(np.mean(hits[...,-1]!=hits[...,j])),
                           disagreement=float(np.mean(pred[...,-1]!=pred[...,j])),
                           wrong_teacher_and_different=float(np.mean(
                               (pred[...,-1]!=pred[...,j])&(y[...,0]!=teach[...,0]))),
                           teacher_delta=float((agree[...,-1].mean()-agree[...,j].mean())*100))
    return scores


def analyze(root,online=False):
    truth = labels(root,online)
    cells = {}
    for s,h in CELLS:
        y = truth[s]
        require(y.shape==(src.REPS,src.QUERY[s]) and y.dtype==np.uint8 and y.max()<src.CLASSES[s],
                "Unexpected true classes")
        with np.load(root/f"{s}_{h}.npz") as f:
            d = dict(f)
        validate(d,s)
        np.testing.assert_array_equal(truth[s+"_ids"],d["ids"])
        p,a = d["pred"],d["action"]
        result = {k:panel(p[:,i:i+1],y,d["teacher"]) for i,k in enumerate(ch.MODES)}
        result["primary"] = panel(p[:,:2],y,d["teacher"])
        stress = [k for k in ch.MODES[2:] if k!="clean"]
        fractions = {k:(np.bincount(a[:,i,:,-1].ravel(),minlength=len(ACTIONS))/
                        a[:,i,:,-1].size).tolist() for i,k in enumerate(ch.MODES)}
        positive = result["primary"]
        flags = dict(primary=positive["selected"]["contrast"]["low"]>.5,
                     matched_fixed=all(positive[k]["contrast"]["low"]>.5 for k in FIXED),
                     window=all(positive[k]["contrast"]["low"]>.5 for k in
                                ("nearest","energy","regression")),
                     clean=result["clean"]["raw"]["contrast"]["low"]>-.3,
                     stress=all(result[k]["raw"]["contrast"]["low"]>-1. for k in stress))
        cells[s+"_"+h] = dict(selected=[FIXED[j] for j in d["validation"].argmax(1)],
                               bytes=d["bytes"][:,0].tolist(),actions=fractions,
                               teacher_accuracy=float((y==d["teacher"]).mean()*100),
                               metrics=result,checks=flags)
    return dict(cells=cells,all_checks=all(all(c["checks"].values()) for c in cells.values()))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("step",choices=("join","verify","sources"))
    cli.add_argument("--root",type=Path,default=OUTPUT)
    args = cli.parse_args()
    res = analyze(args.root,args.step!="verify")
    dest = args.root/"metrics.json"
    if args.step=="join":
        save(dest,res)
    require(json.loads(dest.read_text())==res,"Results differ")
    for k,v in res["cells"].items():
        m = v["metrics"]["primary"]
        print(k,v["checks"],m["router"]["accuracy"],m["selected"]["contrast"])
