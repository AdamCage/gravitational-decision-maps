"""Evaluate the frozen follow-up against the next K49 labels, with exact ID checks."""
import argparse
import json

import numpy as np
from threadpoolctl import threadpool_limits

from drift_study import lock
from physical_study.audit import _equal, _require
from physical_study.common import digest
from . import extension as e, extension_scoring as s

OUTPUT = e.t.BASE/"extension_results"
BOUND = "9b8e02e11f1b838d8be13883c170584a56ac13ee4d542722c533b6f2eefd1a90"


def evaluate(check_source=False,write=False,output=OUTPUT):
    _equal(lock.checksum(e.ROOT/"lock.json"),BOUND,"Expected the v0.53.0 decisions")
    a,src = e.verify(check_source)
    ids,h = src["ids"],src["hashes"]
    path = output/"targets.npz"
    if write:
        output.mkdir(exist_ok=False)
        labels = e.source.test_targets(ids,h)
        with path.open("xb") as f:
            np.savez_compressed(f,ids=ids,hashes=h,labels=labels)
    with np.load(path,allow_pickle=False) as archive:
        _require(sorted(archive.files)==["hashes","ids","labels"] and
                 np.array_equal(archive["ids"],ids) and np.array_equal(archive["hashes"],h),
                 "Unexpected follow-up target order")
        y = archive["labels"]
    _require(y.dtype==np.uint8 and y.shape==ids.shape,"Follow-up label matrix")
    if check_source:
        _require(np.array_equal(y,e.source.test_targets(ids,h)),"Follow-up source labels")
    report = dict(decisions=BOUND,targets=digest(path),**s.score(a,y.reshape(a["ids"].shape)))
    result = output/"report.json"
    if write:
        lock.write_json(result,report)
    _equal(report,lock.read(result),"Follow-up metrics")
    _require({p.name for p in output.iterdir()}=={"targets.npz","report.json"},"Follow-up files")
    return report


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check-source",action="store_true")
    cli.add_argument("--write",action="store_true")
    with threadpool_limits(limits=1):
        print(json.dumps(evaluate(**vars(cli.parse_args()))["gates"],indent=2))
