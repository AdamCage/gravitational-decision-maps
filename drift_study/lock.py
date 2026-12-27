"""Verify the decisions before any join to the held-out classes."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from physical_study.audit import _equal, _object, _require
from physical_study.common import digest
from . import audit, experiment as ex, meter, streams

BASE = Path(__file__).parent
LOCK = BASE/"decision_hashes.json"


def read(path):
    return json.loads(path.read_bytes(), object_pairs_hook=_object)


def checksum(path):
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def _raw_check(data, info, cal, z, p):
    _equal(ex._fingerprints(cal, z, p), info["inputs"], "Input digests")
    _require(np.array_equal(p["states"], data["states"]), "Wrong state assignment")
    q = p["query"]
    clean = z[ex.CAL:].reshape(q.shape)
    _require(np.array_equal(ex._pred(q), data["pred/raw"]) and
             np.array_equal(ex._pred(clean), data["clean"]), "Wrong reference decisions")
    e = q - clean
    errors = np.column_stack((np.abs(e).mean((1,2)), (e*e).mean((1,2))))
    _require(np.array_equal(errors, data["error/raw"]), "Raw error summaries")
    hits = (ex._pred(p["probe_x"]) == ex._pred(p["probe_z"])).sum(1)
    mae = abs(p["probe_x"]-p["probe_z"]).mean(axis=(1,2))
    _require(np.array_equal(hits, data["probe_hits"][:,2]) and
             np.array_equal(mae, data["probe_mae"][:,2]), "Probe reference summaries")


def _expected_keys():
    return ({"clean","clean_switch","states","ids","probe_hits","probe_mae"} |
            {k+n for n in ex.METHODS for k in ("pred/","error/")} |
            {"mode/"+n for n in ex.POLICIES} | {"diag/"+n for n in ex.DETECTORS})


def _check_fit(info, source, tag, i):
    s, p = ex.roster()[tag]
    seeds = meter.SEEDS if p == "meter" else streams.SEEDS
    _require(info["source"] == s == source and info["panel"] == p and info["rep"] == i
             and info["seed"] == seeds[i] and info["d"] == ex.sources.CLASSES[s], "Fit roster")
    _require(set(info["extra"]) == {"sparse","neural"} and info["parameter_bytes"] > 0,
             "Missing fits")
    return {k:info[k] for k in ("reference", "seed", "coupled", "side_sha256", "full_hits",
                               "context_hits", "extra")}


def _ids(source):
    primary = ex.source_data(source)
    if source == "external":
        _, old = ex.sources._previous(source)
        _require(not np.intersect1d(old, primary["ids"]).size, "Prior external rows reused")
        _require(len(np.unique(primary["hashes"])) == 5120, "Duplicate external pixel hashes")
        return primary, None
    ids = meter._reference(source)["ids"]
    _require(not np.intersect1d(ids, primary["ids"]).size, "Reused simulation IDs")
    names = [f"fresh_{source}", f"{source}_h2d", f"{source}_d2h"]
    if source == "letters":
        names += ["arof_7_matched", "pluto_15_matched"]
    for tag in names:
        with np.load(BASE.parent/"adaptive_study"/"predictions"/(tag+".npz"), allow_pickle=False) as old:
            _require(not np.intersect1d(old["ids"], ids).size, "Old measured IDs reused")
    return primary, ids


def build(folder=ex.DEST, records=None):
    acquisition = read(BASE/"acquisition.json")
    roster = ex.roster()
    _require({p.name for p in folder.iterdir() if p.is_file()} ==
             {tag+suffix for tag in roster for suffix in (".npz",".json")}, "Decision file roster")
    files = {}
    for source in streams.SOURCES:
        primary, meter_ids = _ids(source)
        simulations = [streams.generate(z, source, i) for i,z in enumerate(primary["z"])]
        readings = list(meter.runs(source, records)) if records is not None and meter_ids is not None else []
        fits = {}
        for tag,(s, p) in roster.items():
            if s != source:
                continue
            archive, runs = ex.read(folder, tag)
            ids = meter_ids if p == "meter" else primary["ids"]
            _require(archive.keys() == _expected_keys() and len(runs) == 5 and
                     all(a.shape[0] == 5 for a in archive.values()), "Unexpected report fields")
            _require(np.array_equal(ids,archive["ids"].reshape(5,-1)) and
                     len(np.unique(ids)) == ids.size, "Wrong payload IDs")
            for i,info in enumerate(runs):
                fit = _check_fit(info, s, tag, i)
                data = {k:a[i] for k,a in archive.items()}
                audit.check(data, info)
                clean = data["clean_switch"]
                _require(clean.shape == data["clean"].shape and clean.dtype == np.uint8 and
                         clean.max() < info["d"], "Bad clean-control decision")
                if p != "meter":
                    _equal(fits.setdefault(i, fit), fit, "Changed fit across stress conditions")
                    x, panels = simulations[i]
                    _raw_check(data, info, x, primary["z"][i], panels[p])
                else:
                    _equal(acquisition["records"][f"{s}_h2d_{i}.json"], info["record"], "Measurement")
                    _require(np.array_equal(streams.meter_states(s,i), data["states"]), "Wrong scale order")
                    if readings:
                        row = readings[i]
                        x, panels = ex.inputs(s,i,row)
                        _equal(info["record"], row["metadata"], "Physical log")
                        _raw_check(data, info, x, row["z"], panels[p])
            files[tag] = dict(json=checksum(folder/(tag+".json")), npz=digest(folder/(tag+".npz")))
    _require(len(files) == 20, "Incomplete panels")
    return dict(registration=acquisition["registration"], archive=acquisition["zip_sha256"],
                acquisition=checksum(BASE/"acquisition.json"), files=files)


def verify(records=None):
    actual = build(records=records)
    _equal(read(LOCK), actual, "Decision lock")
    return len(actual["files"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--bind", action="store_true")
    cli.add_argument("--records", type=Path)
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        if args.bind:
            if args.records is None:
                cli.error("Supply all new recordings to bind the decisions")
            write_json(LOCK, build(records=args.records))
        print("Verified", verify(args.records), "decision panels")
