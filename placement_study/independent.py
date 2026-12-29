"""Independent enumeration using ordered packets directly, with no learner imports."""
import argparse
from collections import Counter,defaultdict
from fractions import Fraction as F
from itertools import permutations
import json
from math import lcm
from pathlib import Path
import numpy as np

OUT = Path(__file__).parent/"results"
PERM = list(permutations(range(3)))
METHODS = ("roster","single","known","hard","likelihood","site","pooled","factor","forest")
ENCODERS = ("aligned","unordered","rms","step","l2","pitch","dynamic","posture","activity","joint","invariant")


def triple(value,p):
    return int(value[p[0]])*16+int(value[p[1]])*4+int(value[p[2]])


def optimum(masses):
    return sum(max(counts.values()) for counts in masses.values())


def fold(d,y):
    # Every person's observation receives identical total integer weight.
    sizes = list(map(int,d["sizes"]))
    common = lcm(*sizes)
    denom = common*len(sizes)*6
    single = [defaultdict(Counter) for _ in range(1+len(ENCODERS))]
    contextual,identified,named = [defaultdict(Counter) for _ in range(3)]
    result = Counter()
    start = 0
    for i,n in enumerate(sizes):
        scale = common//n
        mappings = []
        for p in PERM:
            h = tuple(sorted(triple(row,p) for row in d["history"][i]))
            mappings.append(h)
        for j in range(start,start+n):
            target = int(y[d["index"][j]])
            z = d["query"][j]
            known = int(triple(z,(0,1,2)))
            for a,p in enumerate(PERM):
                b = triple(z,p)
                if d["short"][i,a,b]==target:
                    result["history4"] += scale
                if d["medium"][i,a,b]==target:
                    result["history16"] += scale
                if d["early"][i,a,triple(d["suffix"][j],p)]==y[d["later_index"][j]]:
                    result["chronological"] += scale
                single[0][b][target] += scale
                identified[i,b][target] += scale
                named[i,known][target] += scale
                contextual[mappings[a],b][target] += scale
                for m,method in enumerate(METHODS):
                    if d["tables"][i,m,a,b]==target:
                        result[method] += scale
                for k,method in enumerate(ENCODERS):
                    v = triple(d["codec_query"][j,k],p)
                    single[k+1][v][target] += scale
                    if d["codec_pred"][i,k,a,v]==target:
                        result[method] += scale
                # Same history slots, each of six independently permuted future packets.
                for q in PERM:
                    if d["tables"][i,0,a,triple(z,q)]==target:
                        result["reset"] += scale
        start += n
    result.update(dict(oracle_single=optimum(single[0]),oracle_history=optimum(contextual),
                       oracle_codes=max(map(optimum,single)),oracle_user=optimum(identified),
                       oracle_named_user=optimum(named)))
    rates = {k:F(result[k],denom) for k in (*METHODS,*ENCODERS,"oracle_single","oracle_history",
                                  "oracle_codes","oracle_user","oracle_named_user")}
    rates["map_reset"] = F(result["reset"],denom*6)
    rates["map_reset_oracle"] = F(optimum(identified),denom)
    for k in ("history4","history16","chronological"):
        rates[k] = F(result[k],denom)
    return rates


def sensitivity(accuracy):
    """Fixed strategy and access class. r is the chance of redrawing the entire mapping."""
    g = accuracy["roster"]-accuracy["oracle_single"]
    loss = accuracy["roster"]-accuracy["map_reset"]
    if loss<=0:
        raise ArithmeticError("The fixed decreasing sensitivity model needs review")
    def lower(r,tv):
        return g-r*loss-2*tv
    return dict(initial_gain=str(g),reset_cost=str(loss),
                strict_until=str(g/loss) if g>0 else None,
                strict_until_decimal=float(g/loss) if g>0 else None,
                lower_example=str(lower(F(1,10),F(1,100))),
                lower_example_pp=float(100*lower(F(1,10),F(1,100))),
                reset_grid_pp={str(r):float(100*lower(F(r,100),0))
                               for r in (0,5,10,15,20,25,50,100)})


def verify():
    doc = json.loads((OUT/"metrics.json").read_bytes())
    proof = {}
    for s in ("mhealth","dsads"):
        with np.load(OUT/"truth.npz",allow_pickle=False) as t:
            y = t[s]
        scores = []
        for i in range(2):
            with np.load(OUT/f"{s}_{i}.npz",allow_pickle=False) as archive:
                result = fold(dict(archive),y)
            for k,value in result.items():
                reference = F(doc[s]["folds"][str(i)]["exact"][k])
                if value!=reference:
                    raise ValueError(f"{s}/{i}/{k} differs: {value}, {reference}")
            scores.append(result)
        overall = {k:(scores[0][k]+scores[1][k])/2 for k in scores[0]}
        for k,v in overall.items():
            if F(doc[s]["exact_delta"][k])!=overall["roster"]-v:
                raise ValueError(f"Incorrect contrast {k}")
        proof[s] = dict(accuracy={k:str(v) for k,v in overall.items()},
                        sensitivity=sensitivity(overall))
    return proof


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--save",action="store_true")
    proof = verify()
    path = OUT/"exact.json"
    if cli.parse_args().save:
        with path.open("x",encoding="utf-8",newline="\n") as f:
            json.dump(proof,f,indent=2,sort_keys=True)
            f.write("\n")
    if json.loads(path.read_bytes())!=proof:
        raise ValueError("Certificate mismatch")
    for s in proof:
        print(s,proof[s]["sensitivity"])
