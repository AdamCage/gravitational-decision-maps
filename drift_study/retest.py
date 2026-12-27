"""Second, separately frozen study after diagnosing the first experiment."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from gdm_estimators.structural import StructuralChannelSwitch
from gdm_estimators.switching import MODES, ScoreChannelSwitch
from physical_study.audit import _require
from physical_study.common import digest, feature_digest
from . import controls, experiment as ex, retest_audit, retest_meter as meter, sources, streams

BASE = Path(__file__).parent
DEST = BASE/"retest_decisions"
SEEDS = (927151, 927187, 927199, 927251, 927289)
INPUTS = dict(food="8938ad4a9f6aa69817a1e6ed034f108003cf5d0b0d2cc3dff045757500006a36",
              letters="151025d23532a03b0dc4340bbbd37e96af6ff2a58e55a60d48aae340ffd05466",
              external="023b32597b3822b91fa2cc8e59ec323846f603d12b5ea28b40920dfcecabff1a")
PANELS = ("main","rate","partial","lag","null","clean")
BUDGET = dict(v2=8, v2_1=1, v2_2=2, v2_4=4)
W, N, CAL, FIT = 16, 40, 1280, 1024


def roster():
    return {f"{s}_{k}": (s,k) for s in INPUTS
            for k in PANELS + (("meter",) if s in meter.SOURCES else ())}


def source_data(s):
    path = BASE/"retest_inputs"/(s+".npz")
    _require(digest(path) == INPUTS[s], "Changed retest inputs")
    with np.load(path,allow_pickle=False) as f:
        data = dict(f)
    base, _ = sources._previous(s)
    data["z"] = np.concatenate((base[:,:CAL], data["z"]), axis=1)
    return data


def generate(z, s, rep):
    def rng(stage):
        return np.random.default_rng([SEEDS[rep], streams.SOURCES.index(s), stage])
    d = z.shape[1]
    bank = streams.wiring(d, rng(0))
    alt = streams.rewire(bank, rng(1))
    part = bank.copy()
    rows = rng(2).permutation(d)[:d//4]
    part[rows] = alt[rows]
    indices = np.setdiff1d(np.arange(FIT), streams.probes(s,rep))
    pilot = z[rng(3).permutation(indices)[:W*8].reshape(W,8)]
    state = rng(4).permutation(np.repeat(np.arange(5,dtype=np.uint8), [8,2,2,2,2]))
    cal = streams._events(z[:CAL],bank,rng(5))
    query = z[CAL:].reshape(W,N,d)
    clean = np.concatenate((pilot,query), axis=1)
    def events(b, single=False):
        return streams._events(clean.reshape(-1,d), b, rng(6), single).reshape(clean.shape)
    def round16(x):
        return x.astype("f2").astype("f8")
    noise = rng(7).normal(size=clean.shape)
    stable = events(bank)
    coded = np.stack((stable,events(alt),events(np.eye(d)),round16(clean+.5*noise),round16(clean+.05*noise)))
    main = coded[state,np.arange(W)]
    lag = main.copy()
    h = 8+N//2
    lag[:,:h] = coded[np.r_[state[:1],state[:-1]],np.arange(W),:h]
    partial = np.where((state!=0)[:,None,None],events(part),stable)
    samples = dict(main=main, rate=events(bank,True), partial=partial, lag=lag,
                   null=stable, clean=round16(clean))
    out = {}
    for key, x in samples.items():
        labels = state
        if key in ("rate","null","clean"):
            labels = np.full(W, int(key == "clean"), dtype=np.uint8)
        if key == "partial":
            labels = (state != 0).astype(np.uint8)
        out[key] = dict(query=x[:,8:], probe_x=x[:,:8], probe_z=pilot, states=labels)
    return cal, out


def jobs(family, records):
    if family == "sim":
        for s in INPUTS:
            source = source_data(s)
            for i,z in enumerate(source["z"]):
                yield s,i,dict(z=z,ids=source["ids"][i])
    elif family == "meter":
        for s in meter.SOURCES:
            for row in meter.runs(s,records):
                yield s,row["rep"],row
    else:
        raise ValueError(family)


def inputs(s,i,row):
    if "metadata" in row:
        return ex.inputs(s,i,row)
    _require(set(row) == {"z","ids"}, "Unexpected target field")
    return generate(row["z"],s,i)


def _fit(x,z,seed):
    _require(len(x) == len(z) == CAL, "Train only on calibration")
    model = StructuralChannelSwitch(random_state=seed).fit(
        x[:FIT], z[:FIT], validation=(x[FIT:],z[FIT:]))
    # A view of the same two fitted estimators and calibration reference.
    old = ScoreChannelSwitch(random_state=seed)
    for k in ("full_","context_","inverse_","center_","scale_","reference_","n_features_in_"):
        setattr(old,k,getattr(model,k))
    old.reset()
    extra = controls.fit_controls(x[:FIT],z[:FIT],x[FIT:],z[FIT:],model.full_.context_.bank,seed)
    return model,old,extra


def actions(model, px, pz):
    data = {}
    sizes = []
    for key,n in BUDGET.items():
        model.reset()
        ds = []
        for x,z in zip(px,pz,strict=True):
            ds.append(model.observe(x[:n],z[:n]))
            sizes.append(model.parameter_bytes_)
        data["mode/"+key] = np.array([MODES.index(d.mode) for d in ds], dtype=np.uint8)
        data["struct/"+key] = np.array([[d.gain,d.scale_ratio,d.rms,float(d.alarm)] for d in ds])
    return data, max(sizes)


def work(job):
    source,i,row = job
    with threadpool_limits(limits=1):
        x,panels = inputs(source,i,row)
        z = row["z"]
        seed = int((meter.SEEDS if "metadata" in row else SEEDS)[i])
        model,old,extra = _fit(x,z[:CAL],seed)
        base = dict(d=z.shape[1], source=source, rep=i, seed=seed,
                    reference={str(k):a.tolist() for k,a in old.reference_.items()},
                    coupled=model.full_.n_coupled_, reference_rms=model.reference_rms_,
                    side_sha256=feature_digest(model.full_.context_.bank),
                    extra={k:v.info for k,v in extra.items()})
        if "metadata" in row:
            base["record"] = row["metadata"]
        out = {}
        for panel,p in panels.items():
            decisions,size = actions(model,p["probe_x"],p["probe_z"])
            data,previous,hashes = ex._evaluate(old,extra,p,z[CAL:],row["ids"])
            data.update(decisions)
            for key in BUDGET:
                for prefix in ("pred/","error/"):
                    data[prefix+key] = ex._gather(data,prefix,data["mode/"+key])
            data["clean_switch"] = ex._clean_check(old,z[CAL:],p["probe_z"])
            data["clean_v2"] = ex._clean_check(model,z[CAL:],p["probe_z"])
            info = dict(base, panel=panel, parameter_bytes=size, previous_bytes=previous,
                        scores=hashes,inputs=ex._fingerprints(x,z,p))
            retest_audit.check(data,info)
            out[source+"_"+panel] = data,info
    return out


def run(folder=DEST, records=meter.RECORDS, workers=1, write=False, family=None):
    if write:
        folder.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for kind in ([family] if family else ("sim","meter")):
            results = {k:[] for k,(_,p) in roster().items() if (kind=="meter") == (p=="meter")}
            if write and any((folder/(k+ext)).exists() for k in results for ext in (".npz",".json")):
                raise FileExistsError("Use an empty decision folder")
            for batch in pool.map(work,jobs(kind,records)):
                for tag,pair in batch.items():
                    results[tag].append(pair)
                print("Computed",next(iter(batch)),pair[1]["rep"],flush=True)
            for tag,group in results.items():
                (ex._save if write else ex._compare)(folder, tag, group)
            print("Wrote" if write else "Reproduced",len(results),"panels",flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder",type=Path,default=DEST)
    cli.add_argument("--records",type=Path,default=meter.RECORDS)
    cli.add_argument("--workers",type=int,default=1)
    cli.add_argument("--write",action="store_true")
    cli.add_argument("--family",choices=("sim","meter"))
    run(**vars(cli.parse_args()))
