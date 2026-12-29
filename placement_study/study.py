"""Frozen assignment study. Local manifest, predictions first, evaluation second."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import pickle
import time

import numpy as np
from threadpoolctl import threadpool_limits

from gdm_estimators.roster import PERMS,STATES,codes
from gdm_estimators.packet import features
from .controls import RECEIVERS,ENCODERS,METHODS,WIDTH,Controls,learn,receiver_tables

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"placement_study/results"
SOURCES = ("dsads","mhealth")
FOLDS = tuple((s,i) for s in SOURCES for i in (0,1))
FILES = ("pyproject.toml","uv.lock","gdm_estimators/packet.py","gdm_estimators/roster.py",
         "placement_study/packets.py","placement_study/study.py","placement_study/controls.py",
         "placement_study/risk.py","placement_study/PROTOCOL.md","placement_study/dsads.py",
         "placement_study/mhealth.py")


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def write(p,data):
    with p.open("x",encoding="utf-8",newline="\n") as f:
        json.dump(data,f,ensure_ascii=False,allow_nan=False,indent=2,sort_keys=True)
        f.write("\n")


def digest(p):
    data = p.read_bytes()
    if p.suffix!=".npz":
        data = data.replace(b"\r\n",b"\n")
    return sha256(data).hexdigest()


def lock(root,create=False,seal=False):
    if create:
        root.mkdir(exist_ok=True,parents=True)
    spec = {name:digest(ROOT/name) for name in FILES}
    file = root/"lock.json"
    if create and not seal:
        write(file,spec)
    require(spec==json.loads(file.read_bytes()),"Protocol mismatch")
    if seal:
        doc = {f"{s}_{i}":digest(root/f"{s}_{i}.npz") for s,i in FOLDS}
        doc["lock"] = digest(file)
        file = root/"predictions.json"
        if create:
            write(file,doc)
        require(doc==json.loads(file.read_bytes()),"Predictions mismatch")
    return digest(file)


def load(name):
    if name=="mhealth":
        from .mhealth import load as loader
    elif name=="dsads":
        from .dsads import load as loader
    else:
        raise ValueError("Unknown corpus")
    return loader()


def split(subjects,source,direction):
    people = np.unique(subjects)
    fold = np.array_split(people,2)
    train = np.flatnonzero(np.isin(subjects,fold[direction]))
    parts = []
    for person in fold[1-direction]:
        seed = 273273+int(person)+400*SOURCES.index(source)
        idx = np.flatnonzero(subjects==person)
        require(len(idx)>WIDTH*2,"Insufficient history")
        order = np.random.default_rng(seed).permutation(idx)
        parts.append((int(person),order[:WIDTH],order[WIDTH:],idx[:WIDTH],idx[WIDTH:]))
    return train,parts


def training(data,source,direction):
    """Test labels and time are excluded from the prediction API."""
    train,parts = split(data["subjects"],source,direction)
    x = features(data["signals"])
    y,u = data["y"][train],data["subjects"][train]
    test = {person:(x[h],x[q],x[h0],x[q0]) for person,h,q,h0,q0 in parts}
    return (x[train],y,u,test),parts


def predict(x,y,subjects,test):
    begin = time.perf_counter()
    encoder,model,z = learn(x,y,subjects,"roster")
    receiver_time = time.perf_counter()-begin
    controls = Controls(z,y,subjects)
    records = dict(train_codes=z.astype("u1"),train_labels=y,train_subjects=subjects,
                   settings=np.array([model.mix_,model.temperature_,encoder.training_objective_]),
                   cv=model.validation_accuracy_,leaves=encoder.symbols_,
                   size=np.array([len(pickle.dumps(p,protocol=5)) for p in (encoder,model)]))
    clocks = []
    grouped = {k:[] for k in ("history","query","tables","prefix","suffix","early",
                              "short","medium","codec_query","codec_pred")}
    sizes = []
    encoders = [learn(x,y,subjects,k)[:2] for k in ENCODERS]
    for person,(hx,qx,early,late) in test.items():
        h,q,h0,q0 = map(encoder.transform,(hx,qx,early,late))
        sizes.append(len(q))
        grouped["history"].append(h)
        grouped["query"].append(q)
        grouped["tables"].append(receiver_tables(controls,model,h))
        grouped["prefix"].append(h0)
        grouped["suffix"].append(q0)
        for key,history in (("early",h0),("short",h[:4]),("medium",h[:16])):
            grouped[key].append(np.stack([model.predict(STATES,history=history[:,p]) for p in PERMS]))
        grouped["codec_query"].append(np.stack([e.transform(qx) for e,_ in encoders],axis=1))
        grouped["codec_pred"].append(np.stack([
            [r.predict(STATES,history=e.transform(hx)[:,p]) for p in PERMS]
            for e,r in encoders]))
        start = time.perf_counter()
        for _ in range(50):
            model.predict(q,history=h)
        clocks.append((time.perf_counter()-start)/50)
    records["people"] = np.array(list(test))
    records["sizes"] = np.array(sizes)
    for k,v in grouped.items():
        op = np.concatenate if k in ("query","suffix","codec_query") else np.stack
        records[k] = op(v).astype("u1")
    return records,dict(fit=receiver_time,predict=clocks,total=time.perf_counter()-begin)


def job(key):
    source,i = key
    with threadpool_limits(limits=1):
        inputs,parts = training(load(source),source,i)
        records,clock = predict(*inputs)
        records["index"] = np.concatenate([q for _,h,q,h0,q0 in parts])
        records["later_index"] = np.concatenate([q0 for _,h,q,h0,q0 in parts])
        records["history_index"] = np.stack([h for _,h,q,h0,q0 in parts])
    return records,clock


def run(root,workers):
    lock(root)
    require(not (root/"predictions.json").exists(),"Results already frozen")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(job,FOLDS))
    timing = {}
    for (s,i),(data,t) in zip(FOLDS,results,strict=True):
        with (root/f"{s}_{i}.npz").open("xb") as f:
            np.savez_compressed(f,**data)
        timing[f"{s}_{i}"] = t
    write(root/"timing.json",timing)
    print(lock(root,True,True))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("step",choices=("lock","run","check"))
    cli.add_argument("--root",type=Path,default=OUT)
    cli.add_argument("--workers",type=int,default=2)
    args = cli.parse_args()
    if args.step=="run":
        run(args.root,args.workers)
    else:
        print(lock(args.root,args.step=="lock",args.step=="check"))
