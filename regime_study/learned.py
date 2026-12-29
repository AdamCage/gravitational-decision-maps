"""Independent fit-and-test episodes in the equal-norm-law experiment."""
import json
from math import exp
import numpy as np
from gdm_estimators.gap import IntervalGapClassifier
from .witness import N,W,observations


def bound(n=N,w=W,eps=.025,delta=2/3,gamma=37/63):
    if not (n>=1 and w>=2 and 0<eps<delta/8 and delta<=1 and 0<gamma<=1):
        raise ValueError("Invalid separation or sample size")
    estimation = 4*exp(-2*n*eps**2)
    classification = exp(-2*(w-1)*(delta/2-4*eps)**2)
    learning = 2/((n+1)*(1-exp(-gamma**2/2)))
    return dict(n=n,w=w,eps=eps,delta=delta,gamma=gamma,dkw=estimation,
                context=classification,decision_disagreement=learning,
                improvement_lower=1/12-estimation-classification-learning)


def episode(rng,n,width,windows):
    train = [observations(s,n,rng,True) for s in (0,1)]
    model = IntervalGapClassifier().fit(np.vstack([x for x,y in train]),
             np.concatenate([y for x,y in train]),regime=np.repeat([0,1],n))
    samples = [observations(s,width*windows,rng,True) for s in (0,1)]
    ordered = np.concatenate([x for x,y in samples])
    truth = np.concatenate([y for x,y in samples])
    s = np.repeat([0,1],width*windows)
    rows = []
    for order in (np.arange(len(s)),rng.permutation(len(s))):
        x,y = ordered[order],truth[order]
        decisions = [model.decide(b) for b in np.split(x,2*windows)]
        pred = np.concatenate([d.labels for d in decisions])
        assignment = np.concatenate([d.regime for d in decisions])
        raw,pooled = x.argmax(1),model.predict_pooled(x)
        rows.append([np.mean(raw==y),np.mean(pooled==y),np.mean(pred==y),
                     np.mean(assignment!=s[order])])
    return np.array(rows)


def run(seed=810001,n=N,width=W,repeats=256,windows=16):
    rng = np.random.default_rng(seed)
    trace = np.array([episode(rng,n,width,windows) for _ in range(repeats)])
    report = dict(seed=seed,n_per_domain=n,windows_per_domain=windows,width=width,
                  independent_fits=repeats,sampling_unit="fit and two sets of windows")
    for j,key in enumerate(("homogeneous","permuted_balanced_sample")):
        raw,pooled,local,error = trace[:,j].T
        report[key] = dict(raw_accuracy=float(raw.mean()),pooled_accuracy=float(pooled.mean()),
                           learned_accuracy=float(local.mean()),routing_error=float(error.mean()),
                           paired_gain=float((local-raw).mean()),
                           monte_carlo_se_gain=float((local-raw).std(ddof=1)/np.sqrt(repeats)))
    return report


if __name__=="__main__":
    print(json.dumps(dict(bounds=[bound(),bound(2048,64,.038)],experiment=run(),
                          small_calibration=run(913183,128)),indent=2,allow_nan=False))
