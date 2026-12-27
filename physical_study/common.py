"""Frozen source heads and label-blind correction selection for measured channels."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from gdm_estimators import PairedScoreRepair
from paired_study.controls import train, LIMIT
from paired_study.external import inputs, classify
from .stats import diagnostics, summarize

SOURCES = ("letters","food")
SEEDS = (625241,625277,625301,625319,625351)
N_FIT,N_VAL=1024,256
CAL=N_FIT+N_VAL
ROOT=Path(__file__).resolve().parents[1]
CACHE=ROOT/".research/paired/features"


def digest(path):
    with path.open("rb") as f:
        import hashlib
        return hashlib.file_digest(f,"sha256").hexdigest()


def source_data(name,folder=CACHE):
    """Use exactly the cached source heads of the published experiment."""
    if name not in SOURCES:
        raise ValueError("Invalid source")
    path=folder/(name+".npz")
    previous=json.loads((ROOT/"paired_study/results"/(name+".json")).read_text(encoding="utf-8"))
    hash_value=digest(path)
    if hash_value!=previous["input_sha256"]:
        raise ValueError("Input cache differs from v0.14.0. Use the archived scores for offline replay.")
    with np.load(path,allow_pickle=False) as data:
        ids,cal,test=inputs(data)
        # Permute without consulting evaluation labels. Only the evaluator uses labels.
        order=np.random.default_rng(625007).permutation(len(test))
        labels=data["y_test"].astype(np.uint8)
    return dict(train_ids=ids,cal=np.stack(cal),test=test[order],test_ids=order,
                labels=labels[order],cache_digest=np.array(hash_value))


def frames(source,rep,count,offset=0):
    """Draw a consecutive part of the seeded permutation, without replacement."""
    if not 0<=rep<len(SEEDS) or count<=0 or offset<0:
        raise ValueError("Invalid run")
    idx=slice(offset+rep*count,offset+(rep+1)*count)
    ids=source["test_ids"][idx]
    if len(ids)!=count or len(np.unique(ids))!=count:
        raise ValueError("Not enough unique queries")
    z=np.vstack((source["cal"][rep],source["test"][idx]))
    if (z.shape[0]!=CAL+count or not np.isfinite(z).all() or
            not np.allclose(z.mean(1),0.,atol=1e-10) or
            not np.allclose((z*z).mean(1),1.,atol=1e-10)):
        raise ValueError("Invalid outgoing scores")
    return z,ids,source["labels"][idx]


def feature_digest(z):
    return sha256(np.ascontiguousarray(z,dtype="<f8").tobytes()).hexdigest()


def score(z,x,quant,seed):
    """Fit once using paired training and separate validation only. Never receives test labels."""
    if z.shape!=x.shape or z.shape!=quant.shape or len(z)<=CAL:
        raise ValueError("Non-aligned calibration, test or quantization control")
    if not np.isfinite(x).all() or not np.isfinite(quant).all():
        raise ValueError("Nonfinite received input")
    a,v,q=slice(None,N_FIT),slice(N_FIT,CAL),slice(CAL,None)
    repair=PairedScoreRepair().fit(x[a],z[a])
    methods,_,_=train(x[a],z[a],x[v],z[v],seed)
    full={k:classify(m,x[N_FIT:]) for k,m in methods.items()}
    yv=z[v].argmax(1)
    # Generic gross-range rejection. Any clean score has magnitude <= sqrt(d-1).
    # All other coordinates are left untouched.
    bound=np.sqrt(z.shape[1]-1)
    def reject(u):
        return np.where(abs(u)>bound+1e-9,0.,u).argmax(1).astype(np.uint8)
    full["range_reject"]=reject(x[N_FIT:])
    configs={k:dict(bytes=m.size,config=m.config) for k,m in methods.items()}
    if "student" not in configs:
        # Without a single usable direction this selector abstains on every row.
        full["student"]=full["identity"].copy()
        configs["student"]=dict(bytes=8,config=dict(unavailable=True))
    configs["range_reject"]=dict(bytes=8,config=dict(bound=float(bound)))
    for k,row in configs.items():
        row["hits"]=int((full[k][:N_VAL]==yv).sum())
        if k in methods and row["hits"]!=methods[k].hits:
            raise ArithmeticError("Validation mismatch")
    eligible=[k for k,m in configs.items() if k!="profile" and m["bytes"]<=LIMIT]
    best=max(eligible,key=lambda k:(configs[k]["hits"],-configs[k]["bytes"]))
    corrected=repair.transform(x[q])
    if not np.array_equal(repair.predict(x[N_FIT:]),full["profile"]):
        raise ArithmeticError("Published estimator and benchmark implementation disagree")
    pred={k:val[N_VAL:] for k,val in full.items() if k!="identity"}
    pred.update(clean=z[q].argmax(1),raw=full["identity"][N_VAL:],selected=pred[best]
                if best!="identity" else full["identity"][N_VAL:],quant=quant[q].argmax(1),
                clean_profile=repair.predict(z[q]))
    checks=dict(outgoing_sha256=feature_digest(z),received_sha256=feature_digest(x),
                selected=best,profiles=repair.n_profiles_,methods=configs,
                diagnostics=diagnostics(z[q],x[q],corrected))
    val={k:a[:N_VAL] for k,a in full.items()}
    val["teacher"]=yv
    return checks, {k:p.astype(np.uint8) for k,p in pred.items()},val


def combine(repeats):
    """Pool only disjoint test IDs, resampling whole temporal blocks within each run."""
    archive={}
    def stack(k):
        return np.stack([r[k] for r in repeats])
    for key in ("ids","labels","blocks"):
        archive[key]=stack(key)
    if len(np.unique(archive["ids"]))!=archive["ids"].size:
        raise ValueError("Repeated evaluation identity")
    for group in ("test","val"):
        if any(set(r[group])!=set(repeats[0][group]) for r in repeats):
            raise ValueError("Mismatched control roster")
        for name in repeats[0][group]:
            archive[group+"/"+name]=np.stack([r[group][name] for r in repeats])
    pred={k[5:]:p.ravel() for k,p in archive.items() if k.startswith("test/")}
    n=archive["ids"].shape[1]
    result=summarize(pred,archive["labels"].ravel(),archive["blocks"].ravel(),
                     np.repeat(np.arange(len(repeats)),n))
    result["runs"]=[r["info"] for r in repeats]
    return result,archive


def export(path,result,archive):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.with_suffix(".npz").exists() or path.with_suffix(".json").exists():
        raise FileExistsError("Use fresh report paths")
    data=path.with_suffix(".npz")
    np.savez_compressed(data,**archive)
    result["decisions_sha256"]=digest(data)
    path.with_suffix(".json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",
                                        encoding="utf-8",newline="\n")
    print(path.name,result["contrasts"]["selected"],flush=True)
