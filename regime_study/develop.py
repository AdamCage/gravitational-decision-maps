"""Development only. Existing open adaptive-study examples, never new test sources."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

from adaptive_study import outcomes
from gdm_estimators.regime import RegimeScoreRepair
from . import channels as ch


def trial(job):
    source,rep=job
    ri,labels=outcomes.references(outcomes.OUTPUT)[source]
    with np.load(Path("adaptive_study/predictions")/(source+"_multiple.npz")) as data:
        z=data["source/z"][rep]
        if ri is not None:
            np.testing.assert_array_equal(ri,data["ids"].ravel())
            y=labels.reshape(data["ids"].shape)[rep]
        else:
            y=labels[data["ids"][rep]]
    cal=z[:ch.FIT+ch.VAL]
    # Restrict to a development subset to keep repeated design checks cheap.
    query=z[1280:1792]
    y=y[:len(query)]
    x,modes=ch.simulate(cal,query,[15174,rep,len(query[0])])
    with threadpool_limits(limits=1):
        m=RegimeScoreRepair(random_state=55163+rep).fit(x[:ch.FIT],cal[:ch.FIT],
                    validation=(x[ch.FIT:],cal[ch.FIT:]))
        result=[]
        for name,q in modes.items():
            decisions=m.decisions(q)
            routes=np.concatenate([m.route(block).action for block in np.split(q,len(q)//ch.WIDTH)])
            pred=decisions[np.arange(len(y)),routes]
            acc=np.mean(np.column_stack((decisions,pred))==y[:,None],axis=0)
            result.append((name,acc,np.bincount(routes,minlength=len(m.names))/len(y)))
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--repeats",type=int,default=1,choices=range(1,6))
    args=cli.parse_args()
    jobs=[(s,i) for s in ("food","letters","external") for i in range(args.repeats)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        results=list(pool.map(trial,jobs))
    print("mode",*RegimeScoreRepair.names,"LOO / fractions")
    for panels in zip(*results,strict=True):
        print(panels[0][0],np.round(np.mean([p[1] for p in panels],0)*100,2),
              np.round(np.mean([p[2] for p in panels],0),2))
