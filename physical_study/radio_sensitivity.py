"""Exploratory support counts and reweighting of the five fitted ARoF groups."""
import itertools
import json
from pathlib import Path

import numpy as np

from .audit import verify


def reweight(net, rows):
    """Enumerate all ordered draws of five fitted groups with replacement."""
    if len(net)!=5 or rows<=0:
        raise ValueError("Five group totals and a positive group size required")
    picks = np.array(list(itertools.product(range(5), repeat=5)))
    effects = np.asarray(net)[picks].mean(1)*100./rows
    return np.percentile(effects,[2.5,97.5]).tolist()


def analyze(path):
    verify(path)
    r = json.loads(path.read_bytes())
    caps = [c for run in r["runs"] for c in run["captures"]]
    result = dict(recorded_symbols=sum(c["symbols"] for c in caps),
                  errors=sum(c["symbol_errors"] for c in caps),
                  bit_errors=sum(c["bit_errors"] for c in caps),
                  exhausted=sum(p["exhausted"] for c in caps for p in c["parts"]))
    with np.load(path.with_suffix(".npz"),allow_pickle=False) as a:
        y = a["labels"]
        if y.shape!=(5,1120) or len(caps)!=25:
            raise ValueError("Unexpected group design")
        profile = (a["test/profile"]==y).astype(int)
        for key in ("selected","raw","one_axis"):
            delta = profile-(a["test/"+key]==y)
            net = delta.reshape(25,224).sum(1)
            totals = delta.sum(1)
            if not np.allclose(totals*100./1120,r["contrasts"][key]["by_replicate_pp"]):
                raise ValueError("Inconsistent contrasts")
            result[key] = dict(by_file={c["metadata"]["name"]:int(i) for c,i in zip(caps,net,strict=True)},
                               positive=int((net>0).sum()),negative=int((net<0).sum()),
                               tied=int((net==0).sum()),group_totals=totals.tolist(),
                               reweighted_pp=reweight(totals,1120))
    return result


if __name__=="__main__":
    root = Path(__file__).parent/"radio_results"
    paths = sorted(root.glob("arof_*.json"))
    if len(paths)!=4:
        raise ValueError("Four optical reports required")
    print(json.dumps({p.stem:analyze(p) for p in paths},indent=2,allow_nan=False))
