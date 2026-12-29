"""Exact probabilities for finite subject mixtures and a uniform hidden slot assignment."""
import argparse
from collections import defaultdict, Counter
from fractions import Fraction as F
import json
from pathlib import Path
import numpy as np
from gdm_estimators.roster import LOOKUP,ORBIT,PERMS,codes
from .study import OUT,SOURCES,FOLDS,WIDTH,lock,load,split,write,digest,require
from .controls import RECEIVERS,ENCODERS,METHODS

SCENARIOS = ("history4","history16","chronological","map_reset","map_reset_oracle",
             "oracle_user","oracle_named_user")


def _hits(table,z,y):
    # table[p,b] is a prediction for the RECEIVED triple b, with history permuted by p.
    pred = table[np.arange(6)[:,None],LOOKUP[:,z]]
    return int(np.count_nonzero(pred==y[None,:]))


def _best(counts):
    return sum(max(v.values()) for v in counts.values())


def exact(data,y,y_late):
    """Fixed procedure. No estimation of error rates from simulated permutations."""
    users = data["people"]
    nu = len(users)
    rows = []
    orbits = [defaultdict(Counter) for _ in range(1+len(ENCODERS))]
    contextual = defaultdict(Counter)
    left = 0
    for i,(person,n) in enumerate(zip(users,data["sizes"],strict=True)):
        n = int(n)
        region = slice(left,left+n)
        left += n
        target = y[region].astype(int)
        h = data["history"][i]
        x = codes(data["query"][region])
        q = LOOKUP[:,x]
        tables = data["tables"][i]
        result = {m:F(_hits(tables[j],x,target),6*n) for j,m in enumerate(RECEIVERS)}
        all_x = [x]+[codes(data["codec_query"][region,j]) for j in range(len(ENCODERS))]
        for j,m in enumerate(ENCODERS):
            result[m] = F(_hits(data["codec_pred"][i,j],all_x[j+1],target),6*n)
        for key in ("short","medium"):
            result["history4" if key=="short" else "history16"] = F(
                _hits(data[key][i],x,target),6*n)
        result["chronological"] = F(_hits(data["early"][i],codes(data["suffix"][region]),
                                           y_late[region]),6*n)
        result["map_reset"] = F(int(np.count_nonzero(tables[0][:,q]==target)),36*n)
        for a,z in zip(orbits,all_x,strict=True):
            for (orbit,label),count in Counter(zip(ORBIT[z],target)).items():
                a[int(orbit)][int(label)] += F(count,n*nu)
        unlabelled = defaultdict(Counter)
        named = defaultdict(Counter)
        for a,b in zip(x,target,strict=True):
            unlabelled[int(ORBIT[a])][int(b)] += 1
            named[int(a)][int(b)] += 1
        result["oracle_user"] = F(_best(unlabelled),n)
        result["oracle_named_user"] = F(_best(named),n)
        # New, independent assignment for history and query. User ID is given to the oracle.
        result["map_reset_oracle"] = result["oracle_user"]
        for p in range(6):
            sig = np.bincount(codes(h[:,PERMS[p]]),minlength=64).tobytes()
            for (obs,label),count in Counter(zip(q[p],target)).items():
                contextual[sig,int(obs)][int(label)] += F(count,nu*n*6)
        require(result["map_reset"]<=result["oracle_user"],"Broken assignment bound")
        require(result["roster"]<=result["oracle_named_user"],"Known-person ceiling")
        rows.append(result)
    require(left==len(y)==len(y_late),"Length mismatch")
    overall = {key:sum(r[key] for r in rows)/nu for key in rows[0]}
    overall["oracle_single"] = _best(orbits[0])
    overall["oracle_history"] = _best(contextual)
    overall["oracle_codes"] = max(map(_best,orbits))
    require(overall["single"]<=overall["oracle_single"]<=overall["oracle_user"],
            "One-row bound failed")
    require(overall["oracle_single"]<=overall["oracle_history"]<=overall["oracle_named_user"],
            "Contextual bound failed")
    for m in set(RECEIVERS)-{"known"}:
        require(overall[m]<=overall["oracle_history"],"Accuracy above conditional Bayes")
    return overall,rows,dict(zip(("roster",)+ENCODERS,map(_best,orbits),strict=True))


def read(root,s,i):
    with np.load(root/f"{s}_{i}.npz",allow_pickle=False) as archive:
        return dict(archive)


def join(root):
    checksum = lock(root,seal=True)
    truth = {}
    for s in SOURCES:
        batch = load(s)
        ids = []
        for i in (0,1):
            train,parts = split(batch["subjects"],s,i)
            data = read(root,s,i)
            np.testing.assert_array_equal(train,np.flatnonzero(~np.isin(batch["subjects"],data["people"])))
            np.testing.assert_array_equal(data["train_subjects"],batch["subjects"][train])
            np.testing.assert_array_equal(data["train_labels"],batch["y"][train])
            np.testing.assert_array_equal(data["people"],[p[0] for p in parts])
            for key,expected in (("index",np.concatenate([p[2] for p in parts])),
                                 ("history_index",np.stack([p[1] for p in parts])),
                                 ("later_index",np.concatenate([p[4] for p in parts]))):
                np.testing.assert_array_equal(data[key],expected)
            ids.extend(data["people"].tolist())
        require(len(set(ids))==len(ids)==len(np.unique(batch["subjects"])),"Test fold overlap")
        truth[s] = batch["y"]
    path = root/"truth.npz"
    if not path.exists():
        with path.open("xb") as f:
            np.savez_compressed(f,**truth)
        write(root/"joined.json",dict(predictions=checksum,truth=digest(path)))
    with np.load(path) as a:
        for s in SOURCES:
            np.testing.assert_array_equal(a[s],truth[s])


def pct(obj):
    return {k:float(v*100) for k,v in obj.items()}


def evaluate(root):
    checksum = lock(root,seal=True)
    doc = dict(predictions=checksum,truth=digest(root/"truth.npz"))
    require(doc==json.loads((root/"joined.json").read_bytes()),"Label mismatch")
    with np.load(root/"truth.npz") as a:
        truth = dict(a)
    report = {}
    for s in SOURCES:
        group,folds = {},[]
        for i in (0,1):
            data = read(root,s,i)
            y = truth[s][data["index"]]
            y0 = truth[s][data["later_index"]]
            require(not np.intersect1d(data["index"],data["history_index"]).size,"Overlap")
            total,per_user,code = exact(data,y,y0)
            folds.append(total)
            group[str(i)] = dict(accuracy=pct(total),exact={k:str(v) for k,v in total.items()},
                                 people={str(a):pct(b) for a,b in zip(data["people"],per_user,strict=True)},
                                 queries=int(len(y)),oracle_codes=pct(code),sizes=data["size"].tolist(),
                                 settings=data["settings"].tolist())
        overall = {k:(folds[0][k]+folds[1][k])/2 for k in folds[0]}
        gain = {k:overall["roster"]-v for k,v in overall.items()}
        checks = dict(oracle=gain["oracle_single"]>F(1,200),
                      single=gain["single"]>F(1,200),
                      encoder=min(gain[m] for m in ENCODERS)>F(1,200),
                      receiver=min(gain[m] for m in RECEIVERS[3:])>F(1,200),
                      oracle_by_subject=gain["oracle_user"]>0,
                      oracle_all_codes=gain["oracle_codes"]>0)
        report[s] = dict(folds=group,accuracy=pct(overall),gain=pct(gain),
                         exact_delta={k:str(v) for k,v in gain.items()},checks=checks)
    return report


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("step",choices=("join","check","sources"))
    cli.add_argument("--root",type=Path,default=OUT)
    args = cli.parse_args()
    root = args.root
    if args.step!="check":
        join(root)
    result = evaluate(root)
    if args.step=="join":
        write(root/"metrics.json",result)
    require(result==json.loads((root/"metrics.json").read_bytes()),"Metrics differ")
    for k,item in result.items():
        print(k,{m:round(v,3) for m,v in item["accuracy"].items()})
        print(item["checks"])
