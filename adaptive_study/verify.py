"""Verify the adaptive evidence offline and report both joint decisions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from threadpoolctl import threadpool_limits

from physical_study.audit import _equal, _require
from physical_study.common import CAL, feature_digest
from physical_study.verify import verify_digests as previous_digests
from . import check_latency, experiment, fresh, lock, outcomes, plot, table, vector_check

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent


def _check_file(root, key, expected):
    path = (root / key).resolve()
    _require(path.is_relative_to(root) and path.is_file(), f"Missing material {key}")
    data = path.read_bytes()
    if path.suffix in (".py", ".md", ".json", ".csv", ".svg"):
        data = data.replace(b"\r\n", b"\n")
    _require(sha256(data).hexdigest() == expected, f"SHA-256 mismatch for {key}")


def _wheel(path):
    with ZipFile(path) as package:
        _require(package.testzip() is None, "Damaged distribution")
        for key in ("adaptive.py", "assignment.py", "__init__.py", "repair.py", "_profiles.py"):
            p = ROOT / ("paired_study/profiles.py" if key == "_profiles.py" else "gdm_estimators/"+key)
            src = p.read_bytes().replace(b"\r\n", b"\n")
            if key == "repair.py":
                src = src.replace(b"from paired_study.profiles import ", b"from ._profiles import ")
            installed = package.read("gdm_estimators/"+key).replace(b"\r\n", b"\n")
            _require(src == installed, f"Different wheel implementation for {key}")


def _distinct(current, historical):
    ids = current.ravel()
    _require(len(ids) == len(np.unique(ids)), "Repeated fresh test index")
    for group in historical:
        _require(not np.intersect1d(ids, group).size, "Reused measured test index")


def _ids(tag):
    with np.load(experiment.DEST / (tag+".npz"), allow_pickle=False) as data:
        return data["ids"]


def _measurement_links(records):
    acquisition = lock.read(BASE / "acquisition.json")
    expected = {f"{s}_h2d_{i}.json" for s, i in fresh.ORDER}
    _require(set(acquisition) == expected | {"manifest.json"} and
             set(acquisition["manifest.json"]) == expected, "Acquisition roster")
    for s in fresh.SOURCES:
        tag = "fresh_"+s
        data = lock.read(experiment.DEST / (tag+".json"))
        ids = _ids(tag)
        earlier = [_ids(s+"_"+k) for k in ("multiple", "h2d", "d2h")]
        if s == "letters":
            earlier.extend(_ids(k) for k in experiment.roster("archive")
                           if k.startswith(("pluto_", "arof_")))
        _distinct(ids, earlier)
        for i, run in enumerate(data["runs"]):
            _equal(acquisition[f"{s}_h2d_{i}.json"], run["record"], "Acquisition metadata")
        if records is not None:
            for i, row in enumerate(fresh.runs(s, records, labels=False)):
                run = data["runs"][i]
                _equal(run["record"], row["metadata"], "Recording metadata")
                _require(np.array_equal(ids[i], row["ids"]), "Recording test order")
                for name, a in (("calibration", row["x"][:CAL]), ("teacher", row["z"][:CAL]),
                                ("received", row["x"][CAL:]), ("test_source", row["z"][CAL:])):
                    _require(feature_digest(a) == run[name+"_sha256"], tag+" "+name)
    if records is not None:
        _equal(lock.read(records/"manifest.json"), acquisition["manifest.json"], "Recording manifest")


def verify(records=None, check_source=False):
    evidence = lock.read(BASE / "release.json")
    for key, entry in evidence["files"].items():
        _check_file(ROOT, key, entry["sha256"])
    old = previous_digests()
    _wheel(ROOT / evidence["wheel"])
    frozen = lock.read(lock.LOCK)
    _equal(frozen["registration"], evidence["revisions"]["v0.26.0"], "Registration commit")
    _equal(frozen["fresh_archive"], evidence["fresh_archive"], "New recordings")
    _measurement_links(records)
    decisions = outcomes.evaluate(check_source=check_source)
    vectors = vector_check.verify()
    latency = check_latency.verify()
    return dict(integrity=True, matched_hashes=len(evidence["files"]), earlier_hashes=old,
                fresh_recordings_checked=records is not None, uci_source_checked=check_source,
                vector_conditions=len(vectors["conditions"]), timed_calls=latency["timed_calls"],
                table_rows=table.verify(), figure=plot.verify(), **decisions)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records", type=Path, help="Also decode the unpacked v0.27.0 recording archive")
    cli.add_argument("--check-source", action="store_true", help="Also check the original UCI images")
    with threadpool_limits(limits=1):
        print(json.dumps(verify(**vars(cli.parse_args())), indent=2, allow_nan=False))
