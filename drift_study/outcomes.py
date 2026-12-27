"""Only after locking every decision, align reference classes and score all panels."""
import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from physical_study.audit import _equal, _require
from physical_study.common import digest
from . import experiment as ex, lock, scoring, sources

OUTPUT = ex.BASE/"results"


def _external(output, write, check_source):
    original = ex.source_data("external")
    ids, hashes = original["ids"], original["hashes"]
    path = output/"targets.npz"
    if write:
        labels = sources.test_targets("external", ids, hashes)
        with path.open("xb") as f:
            np.savez_compressed(f, ids=ids, labels=labels, hashes=hashes)
    with np.load(path,allow_pickle=False) as data:
        _require(np.array_equal(ids, data["ids"]) and np.array_equal(hashes, data["hashes"]),
                 "Wrong target order")
        y = data["labels"]
    _require(y.dtype.kind in "iu" and y.shape == ids.shape and y.min() >= 0 and y.max() < 46,
             "Unexpected external class")
    if check_source:
        new = sources.build("external")
        _require(all(np.array_equal(new[k], original[k]) for k in new), "Different UCI scores")
        _require(np.array_equal(y, sources.test_targets("external", ids, hashes)), "Wrong UCI labels")
    return ids, y


def summarise(results):
    groups = {}
    for family, tags in (("simulation", [s+"_main" for s in ex.streams.SOURCES]),
                         ("measurement", [s+"_meter" for s in ex.meter.SOURCES])):
        checks = {tag: results[tag]["passed"] for tag in tags}
        groups[family] = dict(tasks=checks,
            passed={k:all(row[k] for row in checks.values()) for k in ("detection","fixed","selectors")})
    return groups


def evaluate(output=OUTPUT, write=False, check_source=False):
    lock.verify()
    if write:
        output.mkdir(exist_ok=False, parents=True)
    ref_ids, external = _external(output, write, check_source)
    results = {}
    for tag, (source,panel) in ex.roster().items():
        data, runs = ex.read(ex.DEST, tag)
        ids = data["ids"]
        if source == "external":
            _require(np.array_equal(ids.reshape(5,-1), ref_ids), "External alignment")
            y = external.reshape(ids.shape)
        else:
            y = sources.test_targets(source, ids)
        result = scoring.score(data, runs, y)
        _require(result["source"] == source and result["panel"] == panel, "Bad split")
        results[tag] = result
        path = output/(tag+".json")
        if write:
            lock.write_json(path, result)
        else:
            _equal(result, lock.read(path), tag)
    summary = dict(panels=len(results), decisions=lock.checksum(lock.LOCK),
                   external_targets=digest(output/"targets.npz"), **summarise(results))
    if write:
        lock.write_json(output/"summary.json", summary)
    else:
        _equal(summary, lock.read(output/"summary.json"), "Study summary")
    _require({p.name for p in output.iterdir() if p.is_file()} ==
             {t+".json" for t in results} | {"summary.json","targets.npz"}, "Wrong result roster")
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true", help="One-time join after publishing decisions")
    cli.add_argument("--check-source", action="store_true", help="Recompute all external scores and labels")
    cli.add_argument("--output", type=Path, default=OUTPUT)
    with threadpool_limits(limits=1):
        print(json.dumps(evaluate(**vars(cli.parse_args())), indent=2))
