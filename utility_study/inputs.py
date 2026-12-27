"""Assemble the registered source heads. No function here reads a test target."""
from pathlib import Path
import numpy as np

from drift_study import meter as first, retest_meter as second, sources
from physical_study.audit import _require
from physical_study.common import digest
from . import design, k49, legacy, meter

BASE = Path(__file__).parent
FILES = {"food":"6a6715ef87e7ce92170b53143fc6050ff247b59a97199a7ddcc7f736235bf49d",
         "letters":"03878ec4645b8c3b59c4a54ef6044929a8791f98d1311ddc10693e230cb19da7",
         "k49":"a542936280063479f78030acaec54807b5cfaaa26a2dada9c2cc447abdb72379"}


def _disjoint(*values):
    ids = np.concatenate([item.ravel() for item in values])
    _require(ids.dtype.kind in "iu" and ids.min()>=0 and np.unique(ids).size == ids.size,
             "Unexpected reuse within a split")


def data(s):
    _require(s in design.TASKS,"Unknown dataset")
    if s == "external":
        return legacy.build(s)
    path = BASE/"inputs"/(s+".npz")
    _require(digest(path)==FILES[s],"Input digest")
    with np.load(path,allow_pickle=False) as f:
        out = dict(f)
    if s == "k49":
        _require(set(out)=={"cal","dev","query","dev_y","ids","dev_ids","cal_ids","hashes"},
                 "K49 split")
        _disjoint(out["cal_ids"],out["dev_ids"])
        _disjoint(out["ids"])
        _require(out["hashes"].shape==(5,1024) and len(np.unique(out["hashes"]))==5120,
                 "Duplicate K49 pixels")
    else:
        _require(set(out)=={"dev_y","ids","query"} and
                 np.array_equal(out["ids"],legacy._query_ids(s)), "Legacy split")
        old,ids = sources._previous(s)
        out.update(cal=old[:,:1280],dev=old[:,1280:],dev_ids=ids)
        earlier = first._reference(s)["ids"]
        _require(np.array_equal(np.sort(earlier),np.sort(second._reference(s)["ids"])),
                 "Historical measurement groups")
        _disjoint(ids,out["ids"],earlier,meter._reference(s)["ids"])
    return out


def verify(rebuild=False):
    for s in design.TASKS:
        d = data(s)
        classes = 49 if s=="k49" else sources.CLASSES[s]
        for k in ("cal","dev","query"):
            a = d[k]
            _require(a.shape==(5,1280 if k=="cal" else 1024,classes) and a.dtype==np.float64 and
                     np.max(abs(a.mean(2)))<1e-10 and np.max(abs(np.mean(a*a,axis=2)-1))<1e-10,
                     "Score standardization")
        y = d["dev_y"]
        _require(y.shape==d["ids"].shape==d["dev_ids"].shape==(5,1024)
                 and y.dtype.kind in "iu" and y.min()>=0 and y.max()<classes, "Historical targets")
        if rebuild:
            expected = k49.build() if s=="k49" else legacy.build(s)
            _require(d.keys()==expected.keys() and
                     all(a.dtype==expected[k].dtype and np.array_equal(a,expected[k])
                         for k,a in d.items()),"Different scores for "+s)
            if s=="external":
                new = sources.build(s)
                _require(np.array_equal(new["ids"],d["ids"]) and
                         np.array_equal(new["z"],np.concatenate((d["cal"],d["query"]),axis=1)),
                         "Different UCI reconstruction")
    return len(design.TASKS)


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild",action="store_true")
    print("Verified",verify(parser.parse_args().rebuild),"source heads")
