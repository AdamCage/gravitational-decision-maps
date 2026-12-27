"""Verify the cost-aware routing study and follow-up. Report scientific gates separately."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from threadpoolctl import threadpool_limits

from adaptive_study.verify import _check_file
from drift_study import lock
from physical_study.audit import _equal, _require
from physical_study.common import digest
from physical_study.verify import verify_digests
from . import decomposition, extension_outcomes, headroom, inputs, meter, outcomes, table

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
WHEELS = tuple(f"output/wheels/gdm_estimators-0.{v}.0-py3-none-any.whl" for v in (44, 45))


def _files(evidence):
    files = evidence["files"]
    _require(files, "Empty evidence manifest")
    for key, entry in files.items():
        _check_file(ROOT, key, entry["sha256"])
    return len(files)


def _wheel(path):
    """Only v0.45.0 represents the current API. The older wheel is digest-checked."""
    names = ("__init__", "assignment", "repair", "adaptive", "switching",
             "structural", "utility", "_profiles")
    expected = sorted(f"gdm_estimators/{name}.py" for name in names)
    with ZipFile(path) as package:
        _require(package.testzip() is None, "Damaged distribution")
        _equal(expected, sorted(k for k in package.namelist() if k.endswith(".py")),
               "Wheel module roster")
        for key in expected:
            source = "paired_study/profiles.py" if key.endswith("/_profiles.py") else key
            code = (ROOT/source).read_bytes().replace(b"\r\n", b"\n")
            if key.endswith("/repair.py"):
                prefix = b"from paired_study.profiles import "
                _require(code.count(prefix) == 1, "Unexpected repair dependency")
                code = code.replace(prefix, b"from ._profiles import ")
            _require(package.read(key).replace(b"\r\n", b"\n") == code,
                     f"Different v0.45.0 wheel implementation for {key}")


def _sessions(records, evidence, check_source=False):
    acquisition = lock.read(BASE/"acquisition.json")
    _equal(evidence["revisions"]["v0.46.0"], acquisition["registration"], "GPU registration")
    _equal(evidence["archives"]["meter"], acquisition["zip_sha256"], "GPU archive digest")
    if records is None:
        return False
    archive = records.parent/"meter-utility.zip"
    if archive.exists():
        _equal(acquisition["zip_sha256"], digest(archive), "Downloaded GPU ZIP")
    # outcomes.evaluate always decodes supplied records via audit.verify.
    # Here additionally compare their inputs with the original feature cache.
    if check_source:
        session = meter.verify(records, cache=meter.CACHE)
        _equal(acquisition["manifest_sha256"], session["manifest_sha256"], "Raw log digest")
        _require(session["feature_cache_checked"] and session["records"] == 10
                 and session["test_rows"] == 5120, "Incomplete GPU source check")
    return archive.exists()


def verify(records=None, check_source=False):
    """Audit published files. The optional records directory contains manifest.json."""
    from . import plot

    evidence = lock.read(BASE/"release.json")
    _require(set(evidence["revisions"]) == {f"v0.{v}.0" for v in range(42, 55)},
             "Unexpected release history")
    _require(set(WHEELS).issubset(evidence["files"]), "Missing wheel digest")
    current = _files(evidence)
    earlier = sum(_files(lock.read(ROOT/study/"release.json"))
                  for study in ("drift_study", "adaptive_study"))
    earlier += verify_digests()
    _wheel(ROOT/WHEELS[1])

    if records is not None:
        records = Path(records)
    archive = _sessions(records, evidence, check_source)
    _equal(4, inputs.verify(rebuild=check_source), "Source head count")
    main = outcomes.evaluate(records=records, check_source=check_source)
    _equal(26, main["panels"], "Study panel count")
    counts = table.verify()
    _equal(dict(summary=130, comparisons=624), counts, "CSV rows")
    decomposition.verify()
    extension = extension_outcomes.evaluate(check_source=check_source)
    _equal(30720, extension["frames"], "Follow-up frame count")
    _equal(7, len(headroom.verify()), "Hindsight bounds")
    _require(plot.verify(), "Figure drift")
    gates = {family: main[family]["passed"] for family in ("simulation", "measurement")}
    gates["extension"] = extension["gates"]
    return dict(integrity=True, matched_hashes=current, earlier_hash_checks=earlier,
                source_rebuilt=check_source, records_checked=records is not None,
                archive_checked=archive, verified_panels=main["panels"], table_rows=counts,
                extension_frames=extension["frames"], hypotheses=gates)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records", type=Path, help="Unpacked meter-utility.zip, e.g. .research/utility/meter")
    cli.add_argument("--check-source", action="store_true", help="Rebuild from image and feature caches")
    with threadpool_limits(limits=1):
        print(json.dumps(verify(**vars(cli.parse_args())), indent=2, allow_nan=False))
