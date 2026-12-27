"""Acquisition, decoding and frozen scoring of a local DMA-duration measurement channel."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import time

import numpy as np
from threadpoolctl import threadpool_limits

from .common import CAL, SEEDS, SOURCES, combine, digest, export, frames, score, source_data
from .pcie import CudaMeter,device
from .pilot import standards,calibration,encode

KIB=128
N_TEST=1024
DIRECTIONS=("h2d","d2h")
BATCH=256


def now():
    return datetime.now(timezone.utc).isoformat()


def transfers(meter,levels,reverse):
    sizes=encode(levels,KIB).ravel()
    result=np.empty(len(sizes))
    wall=[]
    for i in range(0,len(sizes),BATCH):
        block=sizes[i:i+BATCH]
        result[i:i+len(block)],ns=meter.measure(block,reverse)
        wall.append(ns)
        # Keep the queues short and leave gaps for normal desktop work.
        time.sleep(.003)
    return result.reshape(levels.shape),np.array(wall,dtype=np.int64)


def acquire(base):
    """No fitting, validation-based choices or accuracy calculations here."""
    base.mkdir(exist_ok=True,parents=True)
    data={name:source_data(name) for name in SOURCES}
    with CudaMeter(3*1024**2,BATCH) as meter:
        meter.loop_check()
        for index,seed in enumerate(SEEDS):
            for source in SOURCES[::1 if index%2==0 else -1]:
                ds=data[source]
                z,ids,y=frames(ds,index,N_TEST)
                for direction in DIRECTIONS[::1 if (index+SOURCES.index(source))%2==0 else -1]:
                    tag=f"{source}_{direction}_{index}"
                    path=base/(tag+".npz")
                    log=path.with_suffix(".json")
                    if path.exists() or log.exists():
                        raise FileExistsError(f"Refusing to overwrite {tag}")
                    reverse=direction=="d2h"
                    start=dict(source=source,seed=seed,direction=direction,start_utc=now(),
                               before=device(),cuda_runtime=meter.version,cache=str(ds["cache_digest"]))
                    meter.loop_check()
                    ref=standards(4096,seed+43)
                    for b in range(4):
                        meter.measure(encode(ref[b*BATCH:(b+1)*BATCH],KIB),reverse)
                    pre,w_pre=transfers(meter,ref,reverse)
                    us,w=transfers(meter,z,reverse)
                    post,w_post=transfers(meter,ref,reverse)
                    meter.loop_check()
                    np.savez_compressed(path,us=us,z=z,ids=ids,labels=y,cal_ids=ds["train_ids"][index],
                                        pre=pre,post=post,wall_ns=w,pre_wall_ns=w_pre,post_wall_ns=w_post)
                    start.update(end_utc=now(),after=device(),round_trip=True,sha256=digest(path))
                    log.write_text(json.dumps(start,indent=2)+"\n",encoding="utf-8",newline="\n")
                    print("Recorded",tag,path.stat().st_size,"bytes",flush=True)


def decode(pre,post,us,z,seed):
    """The decoder takes a frozen affine scale from the preamble alone."""
    ref=standards(4096,seed+43)
    s,b=calibration(ref,pre)
    os,ob=calibration(ref,post)
    received=(us-b)/s
    quant=encode(z,KIB)/(KIB*1024.)-11.
    diag=dict(slope=s,offset=b,end_slope=os,end_offset=ob,
              post_reference_mae=float(np.mean(abs((post-b)/s-ref))),
              pre_reference_mae=float(np.mean(abs((pre-b)/s-ref))),
              ideal_max_error=float(np.max(abs(quant-z))))
    return received,quant,diag


def read(base,name,direction,i):
    file=base/f"{name}_{direction}_{i}.npz"
    meta=json.loads(file.with_suffix(".json").read_text(encoding="utf-8"))
    d={"letters":47,"food":101}[name]
    seed=SEEDS[i]
    if ((meta["source"],meta["direction"],meta["seed"])!=(name,direction,seed)
            or not meta["round_trip"] or meta["sha256"]!=digest(file)):
        raise ValueError(f"Invalid record {file.name}")
    with np.load(file,allow_pickle=False) as a:
        z,us=a["z"],a["us"]
        if (z.shape!=us.shape or z.shape!=(CAL+N_TEST,d) or
                a["ids"].shape!=(N_TEST,) or a["labels"].shape!=(N_TEST,)
                or np.unique(a["cal_ids"]).size!=CAL or a["labels"].max()>=d
                or np.min(us)<0 or not np.isfinite(us).all() or
                not np.allclose(z.mean(1),0.,atol=1e-10) or
                not np.allclose((z*z).mean(1),1.,atol=1e-10)):
            raise ValueError("Invalid measured vectors")
        for key in ("pre","post","us"):
            wall=a["wall_ns" if key=="us" else key+"_wall_ns"]
            if len(wall)!=(a[key].size+BATCH-1)//BATCH or np.any(wall<=0):
                raise ValueError("Missing or invalid batch timing")
        x,q,meta_scale=decode(a["pre"],a["post"],us,z,seed)
        meta_scale.update(payload_bytes=int(encode(z,KIB).sum()),
                          batch_wall_seconds=float(a["wall_ns"].sum()*1e-9))
        return z,x,q,a["ids"],a["labels"],a["cal_ids"],meta_scale,meta


def evaluate(base,out):
    for source in SOURCES:
        reference=[]
        for direction in DIRECTIONS:
            runs=[]
            train_ids=[]
            for i,seed in enumerate(SEEDS):
                z,x,q,ids,y,train,scale,meta=read(base,source,direction,i)
                if direction==DIRECTIONS[0]:
                    reference.append((z,ids,y,train))
                elif not all(np.array_equal(a,b) for a,b in zip(reference[i],(z,ids,y,train))):
                    raise ValueError("Different vectors or targets across directions")
                info,pred,val=score(z,x,q,seed)
                info.update(scale=scale,record=meta)
                train_ids.extend(train.tolist())
                runs.append(dict(test=pred,val=val,labels=y,ids=ids,
                                 blocks=np.arange(N_TEST)//32,info=info))
            if len(set(train_ids))!=len(train_ids):
                raise ValueError("Training IDs reused across runs")
            result,archive=combine(runs)
            result.update(source=source,channel=direction)
            export(out/f"{source}_{direction}",result,archive)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("record","evaluate"))
    cli.add_argument("--records",type=Path,required=True)
    cli.add_argument("--out",type=Path)
    args=cli.parse_args()
    with threadpool_limits(limits=1):
        if args.action=="record":
            acquire(args.records)
        elif args.out is not None:
            evaluate(args.records,args.out)
        else:
            cli.error("Specify --out for evaluation")
