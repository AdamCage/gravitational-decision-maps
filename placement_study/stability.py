"""Post-study sensitivity, including a constructive joint-law perturbation certificate."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction as F
import json
from math import lcm
import numpy as np
from .independent import OUT, PERM, triple, optimum


def population(source,r):
    """Integer masses, with the folding direction always available."""
    with np.load(OUT/"truth.npz") as f:
        y = f[source]
    values = []
    for i in range(2):
        with np.load(OUT/f"{source}_{i}.npz") as f:
            values.append(dict(f))
    size = lcm(*(int(n) for a in values for n in a["sizes"]))
    mass,actions = Counter(),{}
    for fold,d in enumerate(values):
        begin = 0
        for person,n in enumerate(d["sizes"]):
            n = int(n)
            block = slice(begin,begin+n)
            begin += n
            base = Counter(zip(map(tuple,d["query"][block].tolist()),y[d["index"][block]].tolist()))
            for a,p in enumerate(PERM):
                history = tuple(sorted(triple(row,p) for row in d["history"][person]))
                for b,q in enumerate(PERM):
                    weight = (r.denominator-r.numerator)*6*int(a==b)+r.numerator
                    if not weight:
                        continue
                    for (packet,label),count in base.items():
                        x = triple(packet,q)
                        key = (fold,history,x)
                        guess = int(d["tables"][person,0,a,x])
                        if actions.setdefault(key,guess)!=guess:
                            raise ValueError("Frozen mapping is not a function of its observations")
                        mass[key,label] += count*(size//n)*weight
    if sum(mass.values())!=2*len(values[0]["people"])*size*36*r.denominator:
        raise ArithmeticError("Incorrect population mass")
    return mass,actions


def accuracy(mass,pred):
    single = defaultdict(Counter)
    correct = 0
    for (key,y),value in mass.items():
        fold,h,x = key
        single[fold,x][y] += value
        correct += value*int(pred[key]==y)
    total = sum(mass.values())
    top = {k:max(sorted(c),key=c.get) for k,c in single.items()}
    return F(correct,total),F(optimum(single),total),top


def perturb(mass,actions,delta):
    """Move a common fraction of wins from f to a Bayes-optimal restricted rival."""
    full,base,g = accuracy(mass,actions)
    def single(key):
        return g[key[0],key[2]]
    wins = [(k,y) for k,y in mass if y==actions[k] and y!=single(k)]
    available = sum(mass[i] for i in wins)
    n = sum(mass.values())
    if not 0<=delta<=F(available,n):
        raise ValueError("Insufficient exclusive wins for this perturbation")
    part = delta/F(available,n) if available else F()
    q = Counter({k:v*part.denominator for k,v in mass.items()})
    for k,y in wins:
        transfer = mass[k,y]*part.numerator
        q[k,y] -= transfer
        q[k,single(k)] += transfer
    m = n*part.denominator
    tv = F(sum(abs(q[k]-mass[k]*part.denominator) for k in q),2*m)
    new,oracle,_ = accuracy(q,actions)
    if not (sum(q.values())==m and min(q.values())>=0 and tv==delta and
            new==full-delta and oracle==base+delta):
        raise ArithmeticError("Sharpness certificate failed")
    return dict(initial=full,oracle=base,exclusive=F(available,n),fraction=part,
                final=new,modified_oracle=oracle,tv=tv,sharp_gain=new-oracle)


def example():
    r,tv = F(1,10),F(1,100)
    mass,decisions = population("mhealth",r)
    result = perturb(mass,decisions,tv)
    frozen = json.loads((OUT/"exact.json").read_bytes())["mhealth"]["sensitivity"]
    if result["sharp_gain"]!=F(frozen["lower_example"]):
        raise ArithmeticError("Different bound")
    return dict(source="mhealth",redraw=str(r),atoms=len(mass),
                rational={k:str(v) for k,v in result.items()},
                percent={k:float(v*100) for k,v in result.items()})


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--save",action="store_true")
    path = OUT/"sharpness.json"
    result = example()
    if cli.parse_args().save:
        with path.open("x",encoding="utf-8",newline="\n") as f:
            json.dump(result,f,indent=2,sort_keys=True)
            f.write("\n")
    if json.loads(path.read_bytes())!=result:
        raise ValueError("Certificate changed")
    print(result)
