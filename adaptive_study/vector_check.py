"""Post hoc paired vector errors on simulated and fresh conditions only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from gdm_estimators.adaptive import AdaptiveScoreRepair
from physical_study.audit import _equal, _require
from physical_study.common import digest, feature_digest
from . import audit, channels, experiment, fresh, lock, replay


OUT = Path(__file__).parent
METHODS = ("adaptive", "context_boost")
PANELS = {**experiment.roster("sim"), **experiment.roster("fresh")}
WIDTH, DRAWS, SEED = 32, 10000, 622111


def _totals(z, restored):
    """Four additive statistics for each consecutive block of 32 frames."""
    _require(z.shape == restored.shape and len(z) % WIDTH == 0, "Invalid score shape")
    e = np.abs(restored - z).reshape(-1, WIDTH, z.shape[1])
    peaks = (e > .25).sum(2)
    return np.column_stack((e.sum((1, 2)), (e * e).sum((1, 2)), peaks.sum(1),
                            (peaks >= 2).sum(1)))


def _check_totals(totals, d, expected):
    absolute, squares, large, multiple = totals.sum(0)
    n = len(totals) * WIDTH * d
    _equal(dict(mae=float(absolute/n), mse=float(squares/n), large=int(large),
                multiple=int(multiple)), expected, "adaptive errors")


def _bound(folder):
    """Bind only the 23 eligible predictions. No legacy archive is required."""
    manifest = lock.read(lock.LOCK)["files"]
    for tag in PANELS:
        path = folder / (tag + ".json")
        _require(lock.text_digest(path) == manifest[tag]["json"] and
                 digest(path.with_suffix(".npz")) == manifest[tag]["npz"],
                 f"Changed predictions for {tag}")
    return lock.text_digest(lock.LOCK)


def _fit_pair(x, z, seed):
    fit, cal = channels.FIT, channels.CAL
    output = {}
    for key in METHODS:
        options = {} if key == "adaptive" else dict(pursuit=False)
        m = AdaptiveScoreRepair(random_state=seed, **options)
        m.fit(x[:fit], z[:fit], validation=(x[fit:], z[fit:cal]))
        meta = dict(bytes=m.parameter_bytes_, hits=m.validation_hits_,
                    config=dict(seed=seed, coupled=m.n_coupled_, blend=m.blend_,
                                margin=m.margin_, **options))
        output[key] = (m, meta, m.predict(x[fit:]))
    return output


def _one(job, folder):
    kind, tag, row = job
    cal, fit = channels.CAL, channels.FIT
    z, rep, seed = row["z"], row["rep"], int(row["seed"])
    clean = z[cal:]
    if kind == "sim":
        x, queries, _ = channels.simulate(z, row["source"], rep)
        queries = {tag + "_" + k: q for k, q in queries.items()}
    else:
        _require(kind == "fresh", "Unexpected family")
        x, queries = row["x"][:cal], {tag: row["x"][cal:]}
    models = _fit_pair(x, z, seed)
    out = {}
    for name, q in queries.items():
        path = folder / (name + ".json")
        run = lock.read(path)["runs"][rep]
        _require((run["rep"], run["seed"]) == (rep, seed), "Run or seed mismatch")
        for field, a in (("calibration", x), ("teacher", z[:cal]), ("received", q),
                         ("test_source", clean)):
            _require(feature_digest(a) == run[field + "_sha256"], name + " " + field)
        if "metadata" in row:
            _equal(row["metadata"], run["record"], "fresh metadata")
        if "external_digest" in row:
            _equal(row["external_digest"], run["input_sha256"], "external source")
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as data:
            def same(key, a):
                _require(np.array_equal(a, data[key][rep]), f"{name} run {rep} {key}")
            same("ids", row["ids"])
            same("blocks", np.arange(len(q)) // WIDTH)
            same("val/teacher", z[fit:cal].argmax(1))
            same("val/identity", x[fit:].argmax(1))
            same("test/raw", q.argmax(1))
            totals = []
            for key, (model, meta, val) in models.items():
                stored = run["adaptive"] if key == "adaptive" else run["methods"][key]
                _equal(meta, stored, name + " " + key)
                same("val/" + key, val)
                fixed, skipped = model.restore(q)
                same("test/" + key, fixed.argmax(1))
                totals.append(_totals(clean, fixed))
                if key == "adaptive":
                    same("abstain", skipped)
                    _require(feature_digest(fixed) == run["restored_sha256"], name + " restored")
                    _check_totals(totals[-1], z.shape[1], run["errors"]["adaptive"])
        out[name] = np.stack(totals, axis=1)
    return rep, out


def _worker(args):
    with threadpool_limits(limits=1):
        return _one(*args)


def _compute(folder, recordings, workers):
    jobs = list(replay._synthetic(folder))
    jobs.extend(experiment.jobs("fresh", recordings=recordings))
    _require(len(jobs) == 25, "Incomplete calibration design")
    groups = {name: [] for name in PANELS}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, batch in pool.map(_worker, ((job, folder) for job in jobs)):
            for name, a in batch.items():
                _require(len(groups[name]) == i, "Out-of-order calibration")
                groups[name].append(a)
            print("Replayed", next(iter(batch)), i, flush=True)
    return {k: np.stack(v) for k, v in groups.items()}


def _summary(a, d):
    """Conditional paired bootstrap. Pool squared errors before taking roots."""
    _require(a.ndim == 4 and a.shape[2:] == (2, 4) and a.dtype == np.float64
             and np.isfinite(a).all() and np.all(a >= 0), "Invalid vector totals")
    large, multiple = a[..., 2], a[..., 3]
    _require(np.all(a[..., 2:] == np.floor(a[..., 2:])) and np.all(multiple <= WIDTH)
             and np.all(large >= 2 * multiple) and np.all(large <= WIDTH + (d - 1) * multiple),
             "Impossible peak counts")
    r, b = a.shape[:2]
    rows = r * b * WIDTH
    n = rows * d
    report = dict(rows=rows, classes=d, contrasts={})
    for method, (absolute, squares, count, multi) in zip(METHODS, a.sum((0, 1)), strict=True):
        report[method] = dict(mae=float(absolute/n), rmse=float(np.sqrt(squares/n)),
                              large=int(count), large_rate=float(count/n),
                              multiple=int(multi), multiple_rate=float(multi/rows))
    rng = np.random.default_rng(SEED)
    totals = np.zeros((DRAWS, 2, 2))
    for series in a:
        indices = rng.integers(b, size=(DRAWS, b))
        totals += series[indices, :, :2].sum(1)
    estimates = totals / n
    estimates[:, :, 1] = np.sqrt(estimates[:, :, 1])
    intervals = np.percentile(estimates[:, 0] - estimates[:, 1], [2.5, 97.5], axis=0)
    for j, metric in enumerate(("mae", "rmse")):
        delta = report["adaptive"][metric] - report["context_boost"][metric]
        report["contrasts"][metric] = dict(delta=delta, ci95=intervals[:, j].tolist())
    return report


def _report(arrays, folder, decision_hash, npz_hash):
    _require(set(arrays) == set(PANELS), "Wrong vector panel roster")
    conditions = {}
    for name, (source, _) in PANELS.items():
        a = arrays[name]
        d = audit.CLASSES[source]
        n = fresh.TEST if name.startswith("fresh_") else channels.QUERY
        _require(a.shape == (5, n // WIDTH, 2, 4), "Wrong vector panel dimensions")
        conditions[name] = _summary(a, d)
        runs = lock.read(folder / (name + ".json"))["runs"]
        for run, totals in zip(runs, a, strict=True):
            _check_totals(totals[:, 0], d, run["errors"]["adaptive"])
    return dict(post_hoc=True, decisions_lock_sha256=decision_hash, vectors_sha256=npz_hash,
                block_frames=WIDTH, seed=SEED, draws=DRAWS, methods=list(METHODS),
                fields=["absolute", "squares", "large", "multiple"], conditions=conditions)


def verify(out=OUT, folder=experiment.DEST):
    """Rebuild summaries and paired intervals without fitting or raw measurements."""
    out, folder = Path(out), Path(folder)
    decision_hash = _bound(folder)
    path = out / "vectors.npz"
    expected = lock.read(out / "vectors.json")
    actual_hash = digest(path)
    _require(expected["vectors_sha256"] == actual_hash, "Vector archive SHA-256 mismatch")
    with np.load(path, allow_pickle=False) as data:
        _require(len(data.files) == len(PANELS), "Unexpected vector archive members")
        result = _report(data, folder, decision_hash, actual_hash)
    _equal(result, expected, "vector report")
    return result


def run(action, out=OUT, folder=experiment.DEST, recordings=fresh.RECORDS, workers=1):
    out, folder = Path(out), Path(folder)
    if action == "verify":
        return verify(out, folder)
    path, meta = out / "vectors.npz", out / "vectors.json"
    if action == "replay":
        result = verify(out, folder)
        arrays = _compute(folder, recordings, workers)
        with np.load(path, allow_pickle=False) as data:
            for tag in PANELS:
                _require(np.array_equal(arrays[tag], data[tag]), tag + " replay changed")
        return result
    _require(action == "write", "Unknown action")
    if path.exists() or meta.exists():
        raise FileExistsError("Use a fresh destination")
    decision_hash = _bound(folder)
    arrays = _compute(folder, recordings, workers)
    result = _report(arrays, folder, decision_hash, "")
    out.mkdir(exist_ok=True, parents=True)
    with path.open("xb") as f:
        np.savez_compressed(f, **arrays)
    result["vectors_sha256"] = digest(path)
    with meta.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    return verify(out, folder)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("write", "verify", "replay"))
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--folder", type=Path, default=experiment.DEST)
    cli.add_argument("--recordings", type=Path, default=fresh.RECORDS)
    cli.add_argument("--workers", type=int, default=1)
    result = run(**vars(cli.parse_args()))
    print("Verified", len(result["conditions"]), "conditions")
