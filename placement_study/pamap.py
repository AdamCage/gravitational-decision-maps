"""Previously public development data only, no new hold-out observations."""
from pathlib import Path
import numpy as np
from tools.pamap2_pairs import read_subjects, _window_starts

CACHE = Path(".research/placement/pamap-dev.npz")


def load():
    if CACHE.exists():
        with np.load(CACHE) as a:
            return dict(a)
    out = []
    for s,time,y,x,z in read_subjects():
        starts,_ = _window_starts(time,y,x,z,200,.025)
        a = z[starts[:,None]+np.arange(200)].reshape(-1,200,3,3).transpose(2,0,1,3)
        out.append((a,y[starts],np.full(len(starts),s),starts))
    batch = {key:np.concatenate([v[j] for v in out],axis=int(j==0))
             for j,key in enumerate(("signals","y","subjects","time"))}
    batch["y"] = np.unique(batch["y"],return_inverse=True)[1]
    CACHE.parent.mkdir(parents=True,exist_ok=True)
    np.savez(CACHE,**batch)
    return batch
