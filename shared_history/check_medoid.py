"""Verify the post-protocol selector by integration over sufficient history events."""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np
from gdm_estimators.roster import PERMS, STATES, codes
from .certificate import law, bound, N, ETA
from .data import KEYS
from .medoid import OrbitMedoidClassifier

OUT = Path(__file__).with_name("results")
CASES = ((0,), (1,), (2,), (1, 2))  # no anchor, 1st only, 2nd only, both


def accuracies(m, eta=ETA):
    a, b = (20/21)**m, (19/21)**m
    one, two = 2*(a-b), 1-2*a+b
    bayes = 1-eta-(1-2*eta)*(12*one+18*b)/105
    hard = bayes-(1-2*eta)*2*two/105
    return dict(bayes=bayes, four=hard, gap=bayes-hard, gap_reveal=bayes-bound(m=m,eta=eta)["ceilings"][3],
                vote_lower=bayes-(1-2*eta)*18*b/105)


def integrate(fit):
    """All 5 profiles times 6 assignments times 21 queries per history event."""
    X, Y = law()
    errors = np.zeros(len(CASES), dtype=int)
    for x, y in zip(X,Y,strict=True):
        for p in PERMS:
            for i, rows in enumerate(CASES):
                h = x[list(rows)][:,p]
                errors[i] += np.count_nonzero(fit.predict(x[:,p],history=h) != y)
    return errors.tolist()


def check(repetitions=128):
    seed = 116584
    rng = np.random.default_rng(seed)
    X,Y = law()
    g = np.repeat(np.arange(5), N)
    recovered = 0
    exact = [108, 72, 72, 0]
    for _ in range(repetitions):
        idx = rng.integers(21, size=len(g))
        y = Y[g,idx] ^ (rng.random(len(idx)) < ETA)
        fit = OrbitMedoidClassifier().fit(X[g,idx], y, subjects=g)
        recovered += int(integrate(fit) == exact)
    return dict(seed=seed, repetitions=repetitions, exact_recoveries=recovered, n=N,
                eta=ETA, errors=exact, history={str(m):accuracies(m) for m in (4,16,64,128)})


def exploratory():
    """Previously scored records. No role in the primary criterion."""
    doc = {}
    for key in KEYS:
        with np.load(OUT/f"{key}.npz") as d, np.load(OUT/f"{key}_pred.npz") as old:
            fit = OrbitMedoidClassifier().fit(d["x"], d["y"], subjects=d["groups"])
            h = d["h"]
            q = np.split(d["q"], d["sizes"].cumsum()[:-1])
            y = np.split(d["truth"], d["sizes"].cumsum()[:-1])
            sizes, hits, delta = [], [], 0
            for i in range(len(h)):
                right = 0
                for j,p in enumerate(PERMS):
                    obs = h[i][:,p]
                    sizes.append(len(fit.compatible(obs)))
                    table = fit.predict(STATES, history=obs)
                    delta += int(np.count_nonzero(table != old["pred"][i,j,0]))
                    right += int(np.count_nonzero(table[codes(q[i][:,p])] == y[i]))
                hits.append(right/(6*len(y[i])))
            doc[key] = dict(compatible=sizes, changed=delta, accuracy=float(np.mean(hits)))
    return doc


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--save", action="store_true")
    args = cli.parse_args()
    output = dict(synthetic=check(), retrospective=exploratory())
    path = OUT/"medoid.json"
    if args.save:
        with path.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(output, f, allow_nan=False, indent=2)
            f.write("\n")
    if json.loads(path.read_bytes()) != output:
        raise ValueError("Medoid replay mismatch")
    print(output["synthetic"])
    for k,v in output["retrospective"].items():
        print(k, sorted(set(v["compatible"])), v["changed"], v["accuracy"])
