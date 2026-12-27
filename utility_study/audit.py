"""Audit unlabeled streams. Refit the small selectors from logged historical feedback."""
import argparse
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

from drift_study import lock, experiment as old
from gdm_estimators import utility as u
from gdm_estimators.adaptive import _response
from gdm_estimators.structural import StructuralChannelSwitch
from physical_study.audit import _equal, _require
from physical_study.common import digest, feature_digest
from . import training as t, design as d, experiment as ex, inputs, meter, routing, scoring

FROZEN = t.BASE/"decision_hashes.json"
ACQUISITION = t.BASE/"acquisition.json"


def files(folder, tags, extra=()):
    names = {tag+ext for tag in tags for ext in (".npz",".json")} | set(extra)
    _require({p.name for p in folder.iterdir() if p.is_file()} == names, "Archive file roster")
    return {name:(lock.checksum if name.endswith(".json") else digest)(folder/name)
            for name in sorted(names)}


def _reference(x,z,info):
    err = x[:d.FIT]-z[:d.FIT]
    bank = _response(err)
    count = int((np.count_nonzero(bank,axis=1)>1).sum())
    _equal(count,info["coupled"],"Coupled rows")
    _equal(feature_digest(bank),info["bank"],"Response bank")
    _equal(feature_digest(x),info["calibration"],"Calibration")
    _equal(feature_digest(z),info["reference"],"Reference")
    instrument = StructuralChannelSwitch()
    instrument.n_features_in_ = bank.shape[0]
    instrument.has_coupling_ = 2*count>=bank.shape[0]
    instrument.reference_rms_ = float(np.median(np.sqrt(np.mean(err**2,axis=1))))
    instrument.side_mass_ = np.abs(bank-np.eye(len(bank))).sum(axis=1)
    instrument.inverse_ = np.linalg.inv(bank)
    return instrument


def _replay(a,info,pack,key):
    x,z,panels = pack
    channel = _reference(x,z,info)
    panel = panels[key]
    _equal(t._log(panel),info["inputs"],"Stream inputs")
    _require(np.array_equal(a["states"],panel["states"]) and
             np.array_equal(a["pred"][:,2],panel["query"].argmax(axis=2)), "Reference decisions")
    _require(bool(a["coupled"][0]) == channel.has_coupling_, "Wrong diagnostic branch")
    for j,q in enumerate(panel["query"]):
        _require(np.allclose(a["free"][j],u.describe(channel,q),atol=1e-12,rtol=1e-12),
                 "Payload features")
        px,pz = panel["probe_x"][j],panel["probe_z"][j]
        for index,b in enumerate(d.BUDGETS[1:]):
            paid = u.probe_features(channel,px[:b],pz[:b])
            _require(np.allclose(a["paid"][j,index],paid,atol=1e-12,rtol=1e-12),
                     "Wrong probe prefix")
        for index,b in enumerate((1,8)):
            raw_hits = (px[:b].argmax(1)==pz[:b].argmax(1)).sum()
            _require(a["hits"][j,index,2]==raw_hits and
                     np.isclose(a["mae"][j,index,2],np.abs(px[:b]-pz[:b]).mean(),
                                atol=1e-12,rtol=1e-12),"Raw probe controls")


def _forecasts(a,model):
    free, paid = a["free"],a["paid"]
    _require(free.shape==(d.W,u.FREE) and np.isfinite(free).all(),"Missing free features")
    values = np.column_stack((np.zeros(d.W),model.value_.predict(free)))
    gains = np.stack([u._predict(pair,u._combine(free,paid,j))
                      for j,pair in enumerate(model.actions_)],axis=1)
    _require(np.array_equal(a["values"],values) and np.array_equal(a["gains"],gains)
             and np.array_equal(a["average"],model.average_budget_gain_)
             and np.array_equal(a["mean_gain"],np.tile(model.average_action_gain_,(d.W,1))),
             "Wrong held-out forecasts")


def check_routes(a,n,classes):
    outputs = routing.routes(a)
    _require(set(a)==set(outputs)|{"pred","states","ids","free","paid","live","values","gains",
             "average","mean_gain","coupled","mae","hits","rms"},"Unexpected fields")
    for k,row in outputs.items():
        _require(a[k].dtype==np.uint8 and np.array_equal(row,a[k]), "Wrong "+k)
    _require(a["pred"].shape==(d.W,3,n) and a["pred"].dtype==np.uint8
             and a["pred"].max()<classes, "Invalid action answers")
    deployed = a["pred"][np.arange(d.W),outputs["mode/"+ex.PRIMARY]]
    _require(a["live"].dtype==np.uint8 and np.array_equal(a["live"],deployed),
             "Wrong deployed decisions")


def audit(records=None):
    _require(set(routing.NAMES)==set(scoring.NAMES) and u.BUDGETS==d.BUDGETS,"Different policies")
    acquisition = lock.read(ACQUISITION)
    if records is not None:
        _equal(meter.verify(records)["manifest_sha256"],acquisition["manifest_sha256"],"GPU session")
    models = ex.trained()
    panel_files = files(ex.OUTPUT,ex.roster())
    trained_files = files(t.TRAIN,t.TAGS,("models.json",))
    for s in d.TASKS:
        src = inputs.data(s)
        for physical in ((False,True) if s in d.PHYSICAL else (False,)):
            model = models[s+("_meter" if physical else "_sim")]
            if physical:
                ids = meter._reference(s)["ids"]
                panels = ("meter",)
                rows = list(meter.runs(s,records)) if records is not None else []
                packs = [ex.build((s+"_meter",i,r)) for i,r in enumerate(rows)]
            else:
                ids = src["ids"]
                panels = d.PANELS
                packs = [ex.build((s+"_sim",i,{k:src[k][i] for k in ("cal","query","ids")}))
                         for i in range(5)]
            for key in panels:
                tag = s+"_"+key
                data,runs = old.read(ex.OUTPUT,tag)
                _require(len(runs)==5 and all(len(v)==5 for v in data.values()),"Missing repeats")
                for i,info in enumerate(runs):
                    a = {k:v[i] for k,v in data.items()}
                    width = 32 if physical else 64
                    _require(info["rep"]==i and info["source"]==s and info["panel"]==key
                             and info["seed"]==(meter.SEEDS if physical else d.SEEDS)[i]
                             and info["channel_bytes"]>0,"Repeat metadata")
                    _require(a["ids"].shape==(16,width) and a["ids"].dtype.kind in "iu" and
                             np.array_equal(a["ids"].ravel(),ids[i]),"Test ID mismatch")
                    check_routes(a,width,src["cal"].shape[-1])
                    _forecasts(a,model)
                    if physical:
                        _equal(acquisition["records"][f"{s}_h2d_{i}.json"]["sha256"],
                               info["record"],"Different measurement")
                        _require(np.array_equal(a["states"],meter.meter_states(s,i)),"GPU states")
                    if packs:
                        _replay(a,info,packs[i],key)
    return dict(training=trained_files,decisions=panel_files,
                acquisition=lock.checksum(ACQUISITION),zip_sha256=acquisition["zip_sha256"])


def verify(records=None):
    _equal(lock.read(FROZEN),audit(records),"Decision archive")
    return len(ex.roster())


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records",type=Path)
    cli.add_argument("--bind",action="store_true")
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        if args.bind:
            if args.records is None:
                cli.error("Supply all ten measured streams for binding")
            lock.write_json(FROZEN,audit(args.records))
        print("Verified",verify(args.records),"decision panels")
