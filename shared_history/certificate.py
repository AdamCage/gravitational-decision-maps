"""Finite-sample certificate and a reproducible check under a noisy synthetic law."""
from argparse import ArgumentParser
from fractions import Fraction
from itertools import permutations
import json
from pathlib import Path
import numpy as np
from gdm_estimators.roster import PERMS, codes
from .ceiling import frontier
from .estimator import OrbitVoteClassifier

MASKS = ((1,1,1), (0,0,0), (1,1,0), (1,0,1), (0,1,1))
ANCHORS = list(permutations(range(4), 2))[:10]
ERRORS = (12, 6, 4, 2, 0)
SEED = 880021
N, ETA = 384, .05
OUT = Path(__file__).with_name("results") / "synthetic.json"


def law():
    """Clean labels from the masks directly, independently of the learner."""
    packets, labels = [], []
    for u, mask in enumerate(MASKS):
        a, b = ANCHORS[2*u]
        c, d = ANCHORS[2*u+1]
        rows = [(3,3,3), (a,a,b), (c,d,c)]
        targets = [1,0,0]
        for active, rep, r in zip(mask, ((0,1,2), (0,1,3), (0,2,3)), (1,2,5), strict=True):
            for i, z in enumerate(permutations(rep)):
                rows.append(z)
                targets.append(int(active and i in (0, r)))
        packets.append(rows)
        labels.append(targets)
    return np.array(packets), np.array(labels)


def bound(n=N, m=128, eta=ETA):
    if not (0 <= eta < .5 and type(n) is int and n > 0 and type(m) is int and m > 0):
        raise ValueError("Invalid sample sizes or flip probability")
    fail = min(1., 105*(1-(1-2*(eta*(1-eta))**.5)/21)**n)
    miss = 2*(20/21)**m-(19/21)**m
    ceilings = [1-eta-(1-2*eta)*k/105 for k in ERRORS]
    lower = 1-eta-(1-2*eta)*miss
    return dict(train_success=1-fail, miss=miss, ceilings=ceilings, conditional=lower,
                expected=(1-fail)*lower+fail*eta, gap=[lower-b for b in ceilings])


def exact():
    x,y = law()
    counts = np.zeros((5, 64, 2), dtype=int)
    for u in range(5):
        counts[u, codes(x[u]), y[u]] = 1
    noisy = 19*counts + counts[:, :, ::-1]  # 19 correct labels and 1 flip per state
    values = frontier(noisy)
    if values != tuple(Fraction(19,20)-Fraction(9*k,1050) for k in ERRORS):
        raise RuntimeError("The theoretical oracle frontier is inconsistent")
    return [str(v) for v in values]


def simulate(repetitions=128):
    """Sample learning and anonymous history. Integrate the complete noisy query law."""
    rng = np.random.default_rng(SEED)
    X,Y = law()
    groups = np.repeat(np.arange(5), N)
    widths = (4,16,64,128)
    hits, recovered = [], 0
    for _ in range(repetitions):
        idx = rng.integers(21, size=len(groups))
        y = Y[groups,idx] ^ (rng.random(len(idx)) < ETA)
        fit = OrbitVoteClassifier().fit(X[groups,idx], y, subjects=groups)
        recovered += int(all(np.array_equal(fit.predict(x, history=x[1:3]), truth)
                             for x,truth in zip(X,Y,strict=True)))
        right = [0]*len(widths)
        for x,truth in zip(X,Y,strict=True):
            h = x[rng.integers(21, size=max(widths))]
            for p in PERMS:
                for j, width in enumerate(widths):
                    labels = fit.predict(x[:,p], history=h[:width,p])
                    right[j] += int((labels == truth).sum())
        hits.append(right)
    average = ETA + (1-2*ETA)*np.mean(hits, axis=0)/(105*6)
    return dict(seed=SEED, n=N, eta=ETA, widths=list(widths), repetitions=repetitions,
                perfect_with_both=recovered, clean_hits=hits, accuracy=average.tolist(),
                exact=exact(), certificate=bound())


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--save", action="store_true")
    args = cli.parse_args()
    result = simulate()
    if args.save:
        with OUT.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(result, f, allow_nan=False, indent=2)
            f.write("\n")
    if result != json.loads(OUT.read_bytes()):
        raise ValueError("Synthetic replay mismatch")
    print({k:v for k,v in result.items() if k != "clean_hits"})
