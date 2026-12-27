"""Generate and repeat predictions without loading held-out labels."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from gdm_estimators.switching import MODES, BUDGETS, ScoreChannelSwitch
from physical_study.audit import _equal, _require
from physical_study.common import digest, feature_digest
from . import audit, controls, meter, sources, streams

BASE = Path(__file__).parent
DEST = BASE / "decisions"
EXTERNAL_SHA256 = "e089ca2768287815c4fa8fbc23d6219c7a5a1547a05d16076aae3296eab9d310"
POLICIES = ("switch", "energy", "teacher", "mae", "probe1", "probe2", "probe4")
METHODS = (*MODES, "sparse", "neural", *POLICIES)
FIXED = METHODS[:5]
DETECTORS = ("switch", "energy", "probe1", "probe2", "probe4")
W, CAL, FIT = streams.WINDOWS, streams.CAL, streams.FIT


def roster():
    return {f"{s}_{k}": (s, k) for s in streams.SOURCES
            for k in streams.PANELS + (("meter",) if s in meter.SOURCES else ())}


def source_data(source):
    if source != "external":
        return sources.build(source)
    path = BASE / "external.npz"
    _require(digest(path) == EXTERNAL_SHA256, "Different external source")
    with np.load(path, allow_pickle=False) as f:
        _require(set(f.files) == {"z", "ids", "hashes"}, "Unexpected external field")
        return dict(f)


def jobs(family, records=meter.RECORDS):
    if family == "sim":
        for s in streams.SOURCES:
            source = source_data(s)
            for i, z in enumerate(source["z"]):
                yield s, i, dict(z=z, ids=source["ids"][i])
    elif family == "meter":
        for s in meter.SOURCES:
            for row in meter.runs(s, records):
                yield s, row["rep"], row
    else:
        raise ValueError("Unexpected experiment")


def inputs(source, i, row):
    z = row["z"]
    if set(row) == {"z", "ids"}:
        return streams.generate(z, source, i)
    _require(set(row) == {"z", "ids", "x", "rep", "states", "probe_x", "probe_z", "metadata"},
             "Unexpected fields in measurement")
    panel = {k: row[k] for k in ("states", "probe_x", "probe_z")}
    panel["query"] = row["x"][CAL:].reshape(W, meter.PAYLOAD, -1)
    return row["x"][:CAL], {"meter": panel}


def _fit(x, z, seed):
    _require(len(x) == len(z) == CAL, "Only calibration pairs may enter training")
    switch = ScoreChannelSwitch(random_state=seed).fit(
        x[:FIT], z[:FIT], validation=(x[FIT:], z[FIT:]))
    extra = controls.fit_controls(x[:FIT], z[:FIT], x[FIT:], z[FIT:],
                                  switch.full_.context_.bank, seed)
    return switch, extra


def _pred(x):
    return x.argmax(axis=-1).astype(np.uint8)


def _models(switch, x):
    return [switch.full_.transform(x), switch.context_.transform(x), x]


def _diagnostic(switch, pilot, target):
    """No states, payloads, group labels, query IDs or clean queries enter here."""
    result = {"switch": switch.observe(pilot, target),
              "energy": switch.inspect(pilot, target, energy_only=True)}
    for n in BUDGETS[:-1]:
        result[f"probe{n}"] = switch.inspect(pilot[:n], target[:n])
    row = {}
    for key, decision in result.items():
        row["diag/"+key] = np.array([decision.statistic, decision.p_value, decision.rms,
                                    decision.concentration, switch.names.index(decision.component)])
        row["mode/"+key] = np.uint8(MODES.index(decision.mode))
    return row


def choose(switch, probes, targets):
    """A sequence of strictly causal receiver decisions plus two selectors on probe outputs."""
    switch.reset()
    rows, sizes, costs, matches = [], [], [], []
    for x, z in zip(probes, targets, strict=True):
        rows.append(_diagnostic(switch, x, z))
        sizes.append(switch.parameter_bytes_)
        estimates = np.stack(_models(switch, x))
        matches.append((_pred(estimates) == _pred(z)).sum(1))
        costs.append(np.abs(estimates-z).mean(axis=(1,2)))
    data = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    hits = data["probe_hits"] = np.stack(matches)
    mae = data["probe_mae"] = np.stack(costs)
    data["mode/teacher"] = np.lexsort((mae, -hits), axis=1)[:, 0].astype(np.uint8)
    data["mode/mae"] = mae.argmin(1).astype(np.uint8)
    return data, max(sizes)


def _score_vectors(switch, extra, x):
    n, b, d = x.shape
    flat = x.reshape(-1, d)
    outputs = _models(switch, flat)
    outputs.extend(extra[k].transform(flat) for k in ("sparse", "neural"))
    for name, scores in zip(FIXED, outputs, strict=True):
        _require(np.isfinite(scores).all() and scores.shape == flat.shape, "Invalid model output")
        yield name, scores.reshape(n, b, d)


def _gather(data, key, modes):
    items = np.stack([data[key+m] for m in MODES], axis=1)
    return items[np.arange(len(modes)), modes]


def _evaluate(switch, extra, panel, truth, ids):
    data, size = choose(switch, panel["probe_x"], panel["probe_z"])
    x = panel["query"]
    z = truth.reshape(x.shape)
    data.update(clean=_pred(z), ids=ids.reshape(z.shape[:2]), states=panel["states"])
    digests = {}
    for k, scores in _score_vectors(switch, extra, x):
        data["pred/"+k] = _pred(scores)
        e = scores - z
        data["error/"+k] = np.column_stack((np.abs(e).mean((1,2)), (e*e).mean((1,2))))
        digests[k] = feature_digest(scores)
    for k in POLICIES:
        for field in ("pred/", "error/"):
            data[field+k] = _gather(data, field, data["mode/"+k])
    return data, size, digests


def _clean_check(model, z, pilots):
    model.reset()
    decisions = [model.observe(p, p) for p in pilots]
    _require(all(d.mode in MODES for d in decisions), "Unknown clean action")
    outputs = np.stack([_pred(s) for s in _models(model, z)])
    clean = outputs.reshape(3, W, -1)
    return clean[[MODES.index(d.mode) for d in decisions], np.arange(W)]


def _fingerprints(x, z, p):
    return {k: feature_digest(v) for k, v in dict(x=x, z=z, probe_x=p["probe_x"],
            probe_z=p["probe_z"], query=p["query"]).items()}


def _work(job):
    source, i, row = job
    with threadpool_limits(limits=1):
        cal, panels = inputs(source, i, row)
        z = row["z"]
        seed = int(streams.SEEDS[i] if "metadata" not in row else meter.SEEDS[i])
        switch, extra = _fit(cal, z[:CAL], seed)
        base = dict(d=z.shape[1], seed=seed, rep=i, source=source,
                    reference={str(k): v.tolist() for k,v in switch.reference_.items()},
                    coupled=switch.full_.n_coupled_, side_sha256=feature_digest(switch.full_.context_.bank),
                    extra={k: v.info for k,v in extra.items()},
                    full_hits=switch.full_.validation_hits_, context_hits=switch.context_.validation_hits_)
        if "metadata" in row:
            base["record"] = row["metadata"]
        result = {}
        for name, panel in panels.items():
            data, size, digests = _evaluate(switch, extra, panel, z[CAL:], row["ids"])
            data["clean_switch"] = _clean_check(switch, z[CAL:], panel["probe_z"])
            info = dict(base, panel=name, parameter_bytes=size, scores=digests,
                        inputs=_fingerprints(cal, z, panel))
            audit.check(data, info)
            result[f"{source}_{name}"] = data, info
    return result


def read(folder, tag):
    info = json.loads((folder/(tag+".json")).read_bytes())
    path = folder / (tag+".npz")
    _require(info["tag"] == tag and info["sha256"] == digest(path), tag+" decisions changed")
    with np.load(path, allow_pickle=False) as f:
        _require(len(set(f.files)) == len(f.files), "Duplicate keys")
        return dict(f), info["runs"]


def _save(folder, tag, outputs):
    path = folder / (tag+".npz")
    _require([r["rep"] for _,r in outputs] == list(range(5)), tag+" missing repeats")
    arrays = {key: np.stack([d[key] for d,_ in outputs]) for key in outputs[0][0]}
    with path.open("xb") as f:
        np.savez_compressed(f, **arrays)
    report = dict(tag=tag, sha256=digest(path), runs=[r for _,r in outputs])
    with path.with_suffix(".json").open("x", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


def _compare(folder, tag, outputs):
    data, runs = read(folder, tag)
    _equal(runs, [r for _,r in outputs], tag)
    for i, (d, _) in enumerate(outputs):
        _require(d.keys() == data.keys(), tag+" array roster")
        for key,a in d.items():
            _require(a.dtype == data[key].dtype and np.array_equal(a, data[key][i]),
                     f"Different {tag} {key} {i}")


def run(families, folder=DEST, records=meter.RECORDS, workers=1, write=False):
    if write:
        folder.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for family in families:
            results = {k: [] for k,(_,p) in roster().items() if (p == "meter") == (family == "meter")}
            if write and any((folder/(k+ext)).exists() for k in results for ext in (".npz",".json")):
                raise FileExistsError("Use an empty decision folder")
            for batch in pool.map(_work, jobs(family, records)):
                for tag, pair in batch.items():
                    results[tag].append(pair)
                print("Computed", next(iter(batch)), pair[1]["rep"], flush=True)
            for tag, outputs in results.items():
                (_save if write else _compare)(folder, tag, outputs)
            print("Wrote" if write else "Reproduced", len(results), "panels", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=DEST)
    cli.add_argument("--write", action="store_true", help="Create decisions without reading test labels")
    cli.add_argument("--family", choices=("sim","meter"))
    cli.add_argument("--records", type=Path, default=meter.RECORDS)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    run([args.family] if args.family else ["sim","meter"], args.out, args.records, args.workers, args.write)
