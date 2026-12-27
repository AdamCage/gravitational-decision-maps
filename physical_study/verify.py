"""Audit frozen evidence and report the scientific decision separately from file integrity."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from . import audit, check_meter, check_radio, mechanism, plot

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verify_digests():
    manifest = json.loads((BASE/"release.json").read_bytes(), object_pairs_hook=audit._object)
    for name, info in manifest["files"].items():
        path = (ROOT / name).resolve()
        check(path.is_relative_to(ROOT) and path.is_file(), f"Missing material {name}")
        content = path.read_bytes()
        if path.suffix in (".py", ".md", ".json", ".svg", ".toml", ".lock"):
            content = content.replace(b"\r\n",b"\n")
        check(sha256(content).hexdigest()==info["sha256"], f"Different content in {name}")
    return len(manifest["files"])


def verify(records=None, measurements=False, cache=None):
    if cache is not None and records is None:
        raise ValueError("A feature cache check requires the raw duration records")
    verified = verify_digests()
    check(plot.make()==(BASE/"effects.svg").read_text(encoding="utf-8"),"Figure drift")
    radio = check_radio.verify(measurements=measurements)
    tests, ids = {}, {}
    for family, folder, count in (("timing","duration_results",4),("radio","radio_results",14)):
        paths = sorted((BASE/folder).glob("*.json"))
        check(len(paths)==count, "Unexpected report count")
        for path in paths:
            tag = path.stem
            r = json.loads(path.read_bytes())
            if family=="timing":
                audit.verify(path)
                check(tag==r["source"]+"_"+r["channel"], "Duration roster")
                check(r["design"]["rows"]==5120, "Duration test count")
                for run in r["runs"]:
                    check_meter._methods(run["methods"],run["profiles"],
                                         check_meter.SOURCES[r["source"]])
                key = r["source"]
            else:
                check(tag in radio["verified"], "Unverified radio condition")
                key = tag.split("_")[0]
            with np.load(path.with_suffix(".npz"),allow_pickle=False) as data:
                indices = data["ids"].ravel()
                check(np.array_equal(ids.setdefault(key,indices),indices), "Changed test IDs")
            if not tag.startswith("pluto_"):
                passed = check_meter._gate(r)["passed"]
                if family=="radio":
                    check(all(p["exhausted"]==0 for run in r["runs"]
                              for c in run["captures"] for p in c["parts"]),"Unexpected replacement")
                tests[tag] = passed
    all_emnist = np.concatenate([ids[k] for k in ("letters","arof","pluto")])
    check(len(np.unique(all_emnist))==len(all_emnist)==11744,"EMNIST test overlap")
    if records is not None:
        check_meter.verify(records, BASE/"duration_results", cache)
        annotated = json.loads((BASE/"duration_mechanism.json").read_bytes())
        for s in check_meter.SOURCES:
            for d in check_meter.DIRECTIONS:
                tag = s+"_"+d
                replay = mechanism.diagnose(records,BASE/"duration_results",s,d)
                audit._equal(replay,annotated[tag],tag)
    return dict(integrity=True, matched_hashes=verified, verified_reports=18,
                unique_test_images=len(all_emnist)+len(ids["food"]),
                raw_duration_replayed=records is not None, source_cache_checked=cache is not None,
                radio_measurements_replayed=measurements,
                registered_criteria=tests,
                primary_duration_passed=tests["letters_h2d"] and tests["food_h2d"],
                primary_arof_passed=tests["arof_7_matched"])


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records",type=Path)
    cli.add_argument("--cache",type=Path)
    cli.add_argument("--measurements",action="store_true")
    with threadpool_limits(limits=1):
        print(json.dumps(verify(**vars(cli.parse_args())),indent=2,allow_nan=False))
