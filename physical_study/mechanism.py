"""Post hoc timing diagnosis. The target vector is used only for error measurement."""
import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .common import CAL, N_FIT, SOURCES, SEEDS
from .timing import DIRECTIONS, read
from paired_study.profiles import learn


def relative_error(x, z, bank):
    """Minimum relative error among the candidate inverses, with the true target known.

    Also measure the relative error when both index and scalar can use the target.
    The latter is an orthogonal projection. Return NaN for an exactly clean row.
    """
    e = x-z
    sq = (e*e).sum(1)
    nz = sq > 0
    best, projection = np.full((2,len(e)),np.nan)
    best[nz] = projection[nz] = 1.
    if len(bank):
        dots = e[nz] @ bank.T
        norm = (bank*bank).sum(1)
        a = x[nz].sum(1,keepdims=True)
        excess = a*(a*norm-2*dots)
        best[nz] = np.sqrt(np.maximum(0.,1. + excess.min(1)/sq[nz]))
        projection[nz] = np.sqrt(np.maximum(0.,1. - (dots*dots/norm).max(1)/sq[nz]))
    return best, projection


def diagnose(base, reports, source, direction):
    data = []
    with np.load(reports/f"{source}_{direction}.npz",allow_pickle=False) as file:
        labels = file["labels"].ravel()
        scores = {k:file["test/"+k].ravel()==labels for k in ("raw","selected","profile","one_axis")}
        for i in range(len(SEEDS)):
            z,x,_,ids,y,*_ = read(base,source,direction,i)
            if not np.array_equal(ids,file["ids"][i]) or not np.array_equal(y,file["labels"][i]):
                raise ArithmeticError("Wrong decisions for meter")
            bank = learn(x[:N_FIT],z[:N_FIT])
            x,z = x[CAL:], z[CAL:]
            e = x-z
            best, proj = relative_error(x,z,bank)
            data.append(np.column_stack((best,proj,(abs(e)>.25).sum(1),
                                         (abs(x)>np.sqrt(x.shape[1]-1)+1e-9).any(1),
                                         abs(x.sum(1))>.1, np.max(abs(e),axis=1))))
    best,proj,count,outside,gate,peak = np.concatenate(data).T
    groups = dict(all=count>=0, no_peak=count==0, single=count==1, multiple=count>=2,
                  outside=outside==1, inside=outside==0)
    result = {}
    for key, use in groups.items():
        n = int(use.sum())
        if not n:
            result[key] = dict(rows=0)
            continue
        hits = {k:int(h[use].sum()) for k,h in scores.items()}
        result[key] = dict(rows=n, hits=hits, gate=int(gate[use].sum()),
                           nonzero=int(np.isfinite(best[use]).sum()),
                           min_residual_le_10pct=int((best[use]<=.1).sum()),
                           projection_le_10pct=int((proj[use]<=.1).sum()),
                           peak_abs_p50_p95_p99=np.percentile(peak[use],[50,95,99]).tolist())
    return result


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records",type=Path,required=True)
    cli.add_argument("--reports",type=Path,default=Path(__file__).parent/"duration_results")
    cli.add_argument("--out",type=Path)
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        analysis = {f"{s}_{k}":diagnose(args.records,args.reports,s,k)
                    for s in SOURCES for k in DIRECTIONS}
    text = json.dumps(analysis,indent=2,allow_nan=False)+"\n"
    if args.out:
        with args.out.open("x",encoding="utf-8",newline="\n") as f:
            f.write(text)
    else:
        print(text,end="")
