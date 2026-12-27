"""One audit of both change-detection studies. Check scientific gates separately."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from threadpoolctl import threadpool_limits

from adaptive_study.verify import _check_file
from physical_study.audit import _equal, _require
from physical_study.common import digest
from physical_study.verify import verify_digests
from . import (breakdown, latency, lock, meter, outcomes, plot, retest_breakdown,
               retest_latency, retest_meter, retest_outcomes, retest_table, table)

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent


def _check_package(version, names):
    path = ROOT/"output"/"wheels"/f"gdm_estimators-{version}-py3-none-any.whl"
    with ZipFile(path) as package:
        _require(package.testzip() is None, "Bad distribution")
        for name in names:
            module = f"gdm_estimators/{name}.py"
            _require(package.read(module).replace(b"\r\n",b"\n") ==
                     (ROOT/module).read_bytes().replace(b"\r\n",b"\n"), f"Wheel source changed {version}")


def _sessions(folder, evidence, check_source=False):
    for module,tag,prefix,archive in ((meter,"v0.34.0","","meter"),
                                      (retest_meter,"v0.38.0","retest_","retest")):
        recorded = lock.read(BASE/(prefix+"acquisition.json"))
        _equal(evidence["revisions"][tag], recorded["registration"], "Acquisition registration")
        _equal(evidence["archives"][archive],recorded["zip_sha256"],"ZIP checksum")
        if folder is not None:
            original = folder / (archive+".zip")
            if original.exists():
                _equal(digest(original),recorded["zip_sha256"],"Downloaded ZIP")
            current = folder / (prefix+"meter")
            summary = module.verify(current,cache=module.CACHE if check_source else None)
            _require(summary["records"] == 10 and summary["test_rows"] == 5120, "Incomplete session")
            _equal(recorded["manifest_sha256"],summary["manifest_sha256"], "Raw log digest")
    for s in meter.SOURCES:
        for i in range(5):
            _require(np.array_equal(np.sort(meter.positions(s)[i]), np.sort(retest_meter.positions(s)[i])),
                     "Retest measurement groups changed")
            _require(not np.intersect1d(meter.probe_rows(s,i),retest_meter.probe_rows(s,i)).size,
                     "Reused meter probes")


def verify(recordings=None, check_source=False):
    evidence = lock.read(BASE/"release.json")
    for key, entry in evidence["files"].items():
        _check_file(ROOT, key, entry["sha256"])
    previous = lock.read(ROOT/"adaptive_study"/"release.json")
    for key,entry in previous["files"].items():
        _check_file(ROOT,key,entry["sha256"])
    earlier = len(previous["files"]) + verify_digests()
    _check_package("0.33.0",("adaptive","switching"))
    _check_package("0.38.0",("adaptive","switching","structural"))
    _sessions(recordings,evidence,check_source)
    if recordings is not None:
        lock.verify(recordings/"meter")
    first = outcomes.evaluate(check_source=check_source)
    second = retest_outcomes.evaluate(check_source=check_source,
             records=None if recordings is None else recordings/"retest_meter")
    _equal(breakdown.report(),lock.read(breakdown.FILE),"Error decomposition")
    _equal(retest_breakdown.report(),lock.read(retest_breakdown.FILE),"Retest decomposition")
    timing = latency.verify(BASE/"latency.json")
    _require(table.verify() == retest_table.verify() == 20, "Missing CSV rows")
    _require(plot.verify(), "Figure drift")
    def gates(study):
        return {k: study[k]["passed"] for k in ("simulation","measurement")}
    return dict(integrity=True, matched_hashes=len(evidence["files"]), earlier_hash_checks=earlier,
                verified_panels=40,
                fresh_sessions_replayed=recordings is not None, source_rebuilt=check_source,
                timing=timing, retest_timing=retest_latency.verify(), v1=gates(first), v2=gates(second))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--recordings", type=Path, help="Parent of meter/ and retest_meter/")
    cli.add_argument("--check-source", action="store_true", help="Recompute from image and feature caches")
    with threadpool_limits(limits=1):
        print(json.dumps(verify(**vars(cli.parse_args())),indent=2))
