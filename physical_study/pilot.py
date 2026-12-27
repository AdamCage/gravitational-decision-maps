"""Unlabeled scale checks only. These references carry no image scores."""
import argparse
import json
from pathlib import Path
import numpy as np
from .pcie import CudaMeter,device


def standards(count,seed):
    if count%32:
        raise ValueError("Use full blocks of 32 levels")
    return np.random.default_rng(seed).permutation(np.tile(np.linspace(-8.,8.,32),count//32))


def encode(z,kib):
    """One unit of score changes the transfer length by kib KiB."""
    if not np.all(np.isfinite(z)) or np.max(abs(z))>10. or not 1<=kib<=512:
        raise ValueError("Outside calibrated range")
    return np.rint((z+11.)*(kib*1024)).astype(np.int32)


def calibration(ref,time):
    unique=np.unique(ref)
    medians=np.array([np.median(time[ref==x]) for x in unique])
    slope,offset=np.polyfit(unique,medians,1)
    if not slope>0:
        raise ArithmeticError("Nonpositive timing slope")
    return slope,offset


def pilot(folder):
    folder.mkdir(exist_ok=True,parents=True)
    if (folder/"standards.npz").exists():
        raise FileExistsError("Use an empty output")
    info=dict(before=device(),series={})
    data={}
    with CudaMeter(3*1024**2,256) as m:
        info["runtime"]=m.version
        m.loop_check()
        for reverse in [False,True]:
            for kib in (32,128):
                name=("d2h" if reverse else "h2d")+str(kib)
                ref=standards(8192,20417)
                blocks=encode(ref,kib).reshape(-1,256)
                m.measure(blocks[0],reverse)
                series=[m.measure(b,reverse) for b in blocks]
                us=np.concatenate([t for t,w in series])
                wall=np.array([w for t,w in series])
                data[name+"_wall_ns"]=wall
                data[name+"_us"]=us
                data[name+"_z"]=ref
                s,b=calibration(ref[:4096],us[:4096])
                err=(us[4096:]-b)/s-ref[4096:]
                info["series"][name]=dict(us_per_unit=s,intercept_us=b,
                    error_percentiles=np.percentile(err,[0,1,25,50,75,99,100]).tolist(),
                    over_quarter=float(np.mean(abs(err)>.25)),seconds=float(wall.sum()*1e-9))
                print(name,info["series"][name],flush=True)
        m.loop_check()
    info["after"]=device()
    np.savez_compressed(folder/"standards.npz",**data)
    (folder/"standards.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    pilot(cli.parse_args().folder)
