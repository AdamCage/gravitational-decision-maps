"""Exact finite witness plus an independent numerical check of the actual selector."""
from fractions import Fraction as F
import argparse
import json
from math import exp
import numpy as np
from gdm_estimators.regime import WindowRiskRouter, _signature

# Integer support in half units, probability weights before normalization.
LAWS = (([0,-3,3],[4,1,1]),([-1,1,-3,3,-5,5],[50,50,13,13,1,1]))
N, W, P = 8192, 64, 24
EPS, ETA, T = .04, .258, .10


def table(law):
    atoms, weights = law
    mass = {}
    for y in (-1,1):
        for a,w in zip(atoms,weights,strict=True):
            mass[(F(2*y+a,2),y)] = F(w,2*sum(weights))
    return mass


def regrets(mass):
    error = [F(),F()]
    bayes = F()
    for x in {x for x,_ in mass}:
        costs = []
        for j in (0,1):
            pred = (1 if x>0 else -1)*(-1 if j and abs(x)<F(3,4) else 1)
            costs.append(mass.get((x,-pred), F()))
            error[j] += costs[-1]
        bayes += min(mass.get((x,y),F()) for y in (-1,1))
    return (*error,bayes)


def exact():
    rows = list(map(table,LAWS))
    moments = [[sum(p*(x-y)**k for (x,y),p in mass.items()) for k in range(7)]
               for mass in rows]
    if moments[0][:6]!=moments[1][:6] or moments[0][6]==moments[1][6]:
        raise ArithmeticError("Moment conditions failed")
    sig = [sum((p for (x,_),p in mass.items() if abs(x)==1),F()) for mass in rows]
    gap = abs(sig[0]-sig[1])
    risks = [regrets(m) for m in rows]
    mixture = {k:(rows[0].get(k,F())+rows[1].get(k,F()))/2
               for k in rows[0].keys()|rows[1].keys()}
    pooled = regrets(mixture)[2]
    oracle = sum(r[-1] for r in risks)/2
    costs = [abs(r[0]-r[1]) for r in risks]
    gate = WindowRiskRouter()
    if not (2*(EPS+ETA)+gate.radius < gap and EPS+ETA <= gate.max_distance
            and min(costs)>T+gate.padding and all(min(r[:2])==r[2] for r in risks)):
        raise ArithmeticError("Insufficient margins")
    f_train = 4*P*exp(-2*N*EPS**2) + 4*exp(-N*T**2/2)
    f_query = 2*P*exp(-2*(W-1)*ETA**2)
    # A bad event is determined without the row to be predicted.
    bound = f_train+f_query
    return dict(moments=[[str(v) for v in m] for m in moments],
                signatures=list(map(str,sig)), risks=[[str(v) for v in r] for r in risks],
                pooled_bayes=str(pooled), informed_bayes=str(oracle),
                average_gap=str(pooled-oracle), minimax_regret=str(1/sum(1/c for c in costs)),
                failure_per_row=bound, train_failure=f_train, query_failure=f_query,
                improvement_lower=float(pooled-oracle)-bound,
                improvement_lower_sharp=float(pooled-oracle)-bound*float(sum(costs)/2))


def observations(mode,n,rng,energy=False):
    a,w = LAWS[mode]
    y = rng.choice([-1,1],size=n)
    t = y+rng.choice(a,size=n,p=np.array(w)/sum(w))/2+rng.uniform(-.1,.1,n)
    if energy:
        c = rng.choice([-1,1],size=n)*np.sqrt(rng.uniform(16,17,n)-t*t)
    else:
        c = rng.normal(size=n)
    x = np.column_stack((c+t,c-t))
    return x,(y<0).astype(int)


def sample(mode,n,rng):
    x,target = observations(mode,n,rng)
    phi = _signature(x,np.eye(2))
    if phi.shape!=(n,P):
        raise ArithmeticError("Signature width changed")
    raw = x.argmax(1)
    flip = raw^(abs((x[:,0]-x[:,1])/2)<.75)
    return phi,np.column_stack((raw,flip)),target


def simulate(seed=284801,windows=1024):
    rng = np.random.default_rng(seed)
    train = [sample(s,N,rng) for s in (0,1)]
    gate = WindowRiskRouter().fit(*(np.stack(a) for a in zip(*train,strict=True)))
    lost = []
    for s in (0,1):
        phi,pred,y = sample(s,windows*W,rng)
        act = np.concatenate([gate.route(b).action for b in np.split(phi,windows)])
        out = pred[np.arange(len(y)),act]
        lost.append(dict(raw=float(np.mean(pred[:,0]!=y)), flip=float(np.mean(pred[:,1]!=y)),
                         router=float(np.mean(out!=y)), wrong_action=float(np.mean(act!=1-s))))
    return dict(seed=seed,windows_per_law=windows,rows_per_window=W,pairs_per_law=N,
                fitted_gains=gate.gains_.tolist(),risk=lost)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--exact-only",action="store_true")
    args = cli.parse_args()
    report = {"exact":exact()}
    if not args.exact_only:
        report["check"] = simulate()
    print(json.dumps(report,indent=2,allow_nan=False))
