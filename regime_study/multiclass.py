"""Exact post-hoc transfer to an artificial paired-class channel and finite head laws."""
from collections import defaultdict
from fractions import Fraction as F
import json
import numpy as np
from .audit import labels
from .experiment import OUTPUT, CELLS, src
from .learned import bound
from .witness import LAWS


def channel(t,n_classes,mode,rng):
    """Emit a d-dimensional observation. T is the clean predicted index."""
    n = len(t)
    a,p = LAWS[mode]
    u = 1-2*(t.astype(int)%2)
    v = u+rng.choice(a,n,p=np.array(p)/sum(p))/2+rng.uniform(-.1,.1,n)
    c = rng.choice([-1,1],size=n)*np.sqrt(rng.uniform(16,17,n)-v*v)
    x = rng.uniform(-9,-8,(n,n_classes))
    i = np.arange(n)
    x[i,t//2*2] = c+v
    x[i,t//2*2+1] = c-v
    return x


def risks(confusion):
    """Count all probability masses exactly. Rows are T, columns true Y."""
    d = len(confusion)
    count = int(confusion.sum())
    if (confusion.shape!=(d,d) or d%2 or not count or np.min(confusion)<0
            or confusion.dtype.kind not in "iu"):
        raise ValueError("Expected an even square count matrix with nonzero mass")
    joint = defaultdict(lambda: [F()]*d)
    oracle = F()
    raw = F()
    for t,y in np.argwhere(confusion>0).tolist():
        pair = t//2
        for s,(support,p) in enumerate(LAWS):
            for a,w in zip(support,p,strict=True):
                # Signed interval center in half-units. All different centers are disjoint.
                k = 2*(1-2*(t%2))+a
                prob = F(int(confusion[t,y])*w,2*count*sum(p))
                joint[s,pair,k][y] += prob
                top = 2*pair+int(k<0)
                dec = top^int(s==0 and abs(k)==1)
                raw += prob*int(top!=y)
                oracle += prob*int(dec!=y)
    pooled = defaultdict(lambda:[F()]*d)
    for (_,pair,k),mass in joint.items():
        for y,prob in enumerate(mass):
            pooled[pair,k][y] += prob
    informed = 1-sum(max(m) for m in joint.values())
    one = 1-sum(max(m) for m in pooled.values())
    if sum(map(sum,pooled.values()))!=1 or not (informed<=one<=raw and informed<=oracle):
        raise ArithmeticError("Risk check failed")
    lower = float(one-oracle)-(1/12-bound()["improvement_lower"])
    return dict(observations=count,raw_risk=str(raw),best_single_risk=str(one),
                reference_risk=str(oracle),informed_bayes_risk=str(informed),
                best_single_accuracy=1-float(one),reference_accuracy=1-float(oracle),
                improvement_lower=lower)


def evaluate(seed=358143,windows=128):
    from gdm_estimators.gap import IntervalGapClassifier
    truth = labels(OUTPUT)
    rng = np.random.default_rng(seed)
    cells = {}
    for s,h in CELLS:
        with np.load(OUTPUT/f"{s}_{h}.npz") as f:
            top = f["teacher"].ravel().astype(int)
            np.testing.assert_array_equal(f["ids"],truth[s+"_ids"])
        y = truth[s].ravel()
        d = src.CLASSES[s]
        counts = np.zeros((d,d),dtype=int)
        np.add.at(counts,(top,y),1)
        record = risks(counts)
        # Uniform calibration inputs need no true classes or source examples.
        t = rng.integers(d,size=(2,8192))
        train = np.vstack([channel(t[j],d,j,rng) for j in (0,1)])
        clf = IntervalGapClassifier().fit(train,t.ravel(),regime=np.repeat([0,1],8192))
        test = rng.integers(len(top),size=(2,windows*64))
        test_x = np.vstack([channel(top[test[j]],d,j,rng) for j in (0,1)])
        actual = np.concatenate([clf.predict(b) for b in np.split(test_x,2*windows)])
        record["simulation_accuracy"] = float(np.mean(actual==y[test.ravel()]))
        record["confusion_T_by_Y"] = counts.tolist()
        cells[s+"_"+h] = record
    return dict(seed=seed,windows_per_mode=windows,cells=cells)


if __name__=="__main__":
    print(json.dumps(evaluate(),indent=2,allow_nan=False))
