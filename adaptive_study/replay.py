"""Recompute all fitted decisions, skipping only nondeterministic clock comparisons."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from physical_study.audit import _equal, _require
from . import channels, experiment, fresh, lock, measurements


def _synthetic(folder):
    for source in channels.SOURCES:
        path = folder/(source+"_multiple")
        meta = lock.read(path.with_suffix(".json"))
        with np.load(path.with_suffix(".npz"),allow_pickle=False) as data:
            for i,z in enumerate(data["source/z"]):
                row = dict(z=z,ids=data["ids"][i],blocks=data["blocks"][i],rep=i,
                           source=source,seed=channels.SEEDS[i])
                if source=="external":
                    row["external_digest"] = meta["runs"][i]["input_sha256"]
                yield "sim",source,row


def _stable(run):
    return {k:v for k,v in run.items() if k not in ("fit_seconds","predict_seconds")}


def _verify_one(pair):
    job,folder = pair
    results = experiment.work(job)
    n = 0
    for name,(run,data) in results.items():
        rep = run["rep"]
        expected = lock.read(folder/(name+".json"))["runs"][rep]
        _equal(_stable(expected),_stable(run),f"{name} repeat {rep}")
        with np.load(folder/(name+".npz"),allow_pickle=False) as archive:
            _require(set(archive.files)==set(data),"Different array roster")
            for key,actual in data.items():
                reference = archive[key][rep]
                _require(actual.dtype==reference.dtype and np.array_equal(actual,reference),
                         f"Different {key} in {name}, repeat {rep}")
                n += 1
    return n


def refit(kinds,workers,folder=experiment.DEST,records=measurements.RECORDS,recordings=fresh.RECORDS):
    lock.verify(folder)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for kind in kinds:
            inputs = _synthetic(folder) if kind=="sim" else experiment.jobs(kind,records,recordings)
            results = list(pool.map(_verify_one,((job,folder) for job in inputs)))
            _require(len(results)==dict(sim=15,archive=50,fresh=10)[kind],"Incomplete comparison")
            print(kind,len(results),"fits,",sum(results),"aligned array slices identical",flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers",type=int,default=1)
    cli.add_argument("--family",choices=experiment.FAMILIES)
    cli.add_argument("--records",type=Path,default=measurements.RECORDS)
    cli.add_argument("--recordings",type=Path,default=fresh.RECORDS)
    args = cli.parse_args()
    refit([args.family] if args.family else experiment.FAMILIES,args.workers,
          records=args.records,recordings=args.recordings)
