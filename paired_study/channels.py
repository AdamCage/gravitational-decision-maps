"""Artificial post-head channels. The fitted predictors receive no nuisance labels."""
import numpy as np


def templates(d, seed):
    """One dominant output and a weaker, randomly wired secondary response."""
    rng = np.random.default_rng(seed)
    bank = np.eye(d)
    j = np.arange(d)
    bank[j,(j+rng.integers(1,d,d))%d]=rng.uniform(.1,.45,d)
    return bank


def observe(y,bank,seed,kind="single"):
    rng = np.random.default_rng(seed)
    n = len(y)
    def event():
        signs = np.where(rng.random((n,1))<.5,1.,-1.)
        return signs*rng.uniform(1.,9.,(n,1))*bank[rng.integers(len(bank),size=n)]
    if kind=="clean":
        x = y
    elif kind=="white":
        x = y+rng.normal(0,.5,y.shape)
    elif kind in ("single","coarse","double"):
        x = y+event()
        if kind=="double":
            x += event()
        if kind=="coarse":
            x = np.round(x*8)/8
    else:
        raise ValueError("Unknown stress channel")
    return x.astype(np.float16).astype(np.float64)
