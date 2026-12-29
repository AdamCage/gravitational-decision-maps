"""Retrospective CPU replay on the ten old adaptive_study H2D recordings.

No new study sources, query labels or generated faults are passed to fitting.
--write fits from measurements in a fresh destination. --refit checks a replay.
The default recomputes all contrasts from saved actions and old labels, offline.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import platform

import numpy as np
import scipy
import sklearn
from threadpoolctl import threadpool_limits

from adaptive_study import fresh
from gdm_estimators import regime
from gdm_estimators.adaptive import AdaptiveScoreRepair
from physical_study.common import digest


ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "results"
MANIFEST = "2d4c96f10cb957b49cb9175e4f2a37a60c2221229db02af5f342d57a1b7d92ad"
SOURCES = ("food", "letters")
ACT = tuple(regime.RegimeScoreRepair.names)
FIXED = ("inverse_full", "context_full", "adaptive_full")
PRED = (*ACT, "router", "nearest", "source_choice", *FIXED, "clean")
WIDTH, FIT, VAL, N = 64, 512, 128, fresh.TEST
NPZ = "archived_decisions.npz"
REPORT = "archived.json"


def _check(ok, msg):
    if not ok:
        raise ValueError(msg)


def _predict(x, z, q, seed):
    """z contains only calibration references. q is the measured payload."""
    fit = (x[:FIT], z[:FIT])
    val = (x[FIT:], z[FIT:])
    m = regime.RegimeScoreRepair(random_state=seed).fit(*fit, validation=val)
    options = m.decisions(q)
    restored, action, nearest, size = [], [], [], []
    for window in np.split(q, N//WIDTH):
        fixed, route = m.restore(window)
        restored.append(fixed.argmax(1))
        action.append(route.action)
        nearest.append(route.distance.argmin(1))
        size.append(route.compatible.sum(1))
    actions = np.concatenate(action)
    routed = np.concatenate(restored)
    np.testing.assert_array_equal(routed, options[np.arange(N), actions])
    # Same six modes and empirical gains as the router. No distance rejection,
    # no minimization over compatible states, no padding, first-index ties.
    best = m.router_.gains_.argmax(1)
    nn = best[np.concatenate(nearest)]
    pred = dict(zip(ACT, options.T, strict=True))
    pred.update(router=routed, nearest=options[np.arange(N), nn],
                source_choice=options[:, best[0]])
    baselines = (regime.DictionaryExpert(random_state=seed),
                 AdaptiveScoreRepair(pursuit=False, random_state=seed),
                 AdaptiveScoreRepair(random_state=seed))
    for name, model in zip(FIXED, baselines, strict=True):
        pred[name] = model.fit(*fit, validation=val).predict(q)
    return dict(**{k: p.astype(np.uint8) for k, p in pred.items()},
                action=actions.astype(np.uint8), nearest_action=nn.astype(np.uint8),
                compatible=np.concatenate(size).astype(np.uint8), choice=best[0],
                model_bytes=m.parameter_bytes_, coupled=m.experts_[0].n_coupled_)


def _job(job):
    source, row = job
    _check("labels" not in row, "Unexpected labels in fitting input")
    cal = slice(fresh.CAL-FIT-VAL, fresh.CAL)
    with threadpool_limits(limits=1):
        out = _predict(row["x"][cal], row["z"][cal], row["x"][fresh.CAL:], row["seed"])
        out["clean"] = row["z"][fresh.CAL:].argmax(1).astype(np.uint8)
    out["ids"] = row["ids"]
    return source, row["rep"], out


def fit(records, workers):
    _check(digest(records/"manifest.json") == MANIFEST, "Changed acquisition manifest")
    jobs = [(s, row) for s in SOURCES for row in fresh.runs(s, records, labels=False)]
    groups = {s: [] for s in SOURCES}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for source, rep, row in pool.map(_job, jobs):
            _check(rep == len(groups[source]), "Run order")
            groups[source].append(row)
            print("Fitted", source, rep, flush=True)
    return {f"{s}/{k}": np.stack([r[k] for r in rows])
            for s, rows in groups.items() for k in rows[0]}


def _summary(s, rows):
    ref = fresh._reference(s, labels=True)  # checks paired_study hashes before joining
    ids, y = rows["ids"], ref["labels"]
    np.testing.assert_array_equal(ids, ref["ids"])
    _check(ids.shape == (5, N) and len(np.unique(ids)) == ids.size, "Repeated query IDs")
    acts = np.stack([rows[k] for k in ACT], axis=-1)
    for key in PRED:
        p = rows[key]
        _check(p.shape == ids.shape and p.dtype == np.uint8 and p.max() < (101 if s == "food" else 47),
               "Bad predictions")
    def pick(a):
        return np.take_along_axis(acts, a[..., None], axis=-1)[..., 0]
    np.testing.assert_array_equal(pick(rows["action"]), rows["router"])
    np.testing.assert_array_equal(pick(rows["nearest_action"]), rows["nearest"])
    np.testing.assert_array_equal(pick(np.broadcast_to(rows["choice"][:, None], ids.shape)),
                                  rows["source_choice"])
    right = rows["router"] == y
    contrasts = {}
    for k in PRED:
        ok = rows[k] == y
        delta = right.astype(int) - ok
        contrasts[k] = dict(hits=int(ok.sum()), accuracy_pp=100*float(ok.mean()),
                            fixed=int((delta == 1).sum()), broken=int((delta == -1).sum()),
                            delta_hits=int(delta.sum()), delta_pp=100*float(delta.mean()),
                            delta_when_raw=int(delta[rows["action"] == 0].sum()),
                            delta_empty_set=int(delta[rows["compatible"] == 0].sum()),
                            by_recording=delta.sum(1).tolist(), hits_by_recording=ok.sum(1).tolist())
    return dict(n=int(y.size), comparisons=contrasts, coupled=rows["coupled"].tolist(),
                model_bytes=rows["model_bytes"].tolist(),
                action_counts={k: (rows["action"] == j).sum(1).tolist() for j, k in enumerate(ACT)},
                empty_sets=(rows["compatible"] == 0).sum(1).tolist(),
                source_choice=[ACT[j] for j in rows["choice"]])


def summarize(arrays):
    return {s: _summary(s, {k.split("/")[1]: v for k, v in arrays.items() if k.startswith(s + "/")})
            for s in SOURCES}


def run(dest=OUT, records=fresh.RECORDS, *, workers=2, write=False, refit=False):
    path, log = dest/NPZ, dest/REPORT
    if write:
        _check(not (path.exists() or log.exists()), "Use a fresh destination")
        dest.mkdir(exist_ok=True, parents=True)
        arrays = fit(records, workers)
        with path.open("xb") as f:
            np.savez_compressed(f, **arrays)
        code = {p: sha256((ROOT/p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                for p in ("gdm_estimators/regime.py", "gdm_estimators/adaptive.py",
                          "adaptive_study/fresh.py", "regime_study/archived.py")}
        parameters = regime.RegimeScoreRepair().get_params()
        parameters.pop("random_state")
        report = dict(retrospective=True, manifest_sha256=MANIFEST, npz_sha256=digest(path),
                      fit=FIT, validation=VAL, offset=fresh.CAL-FIT-VAL, query=N, window=WIDTH,
                      random_state_by_rep=fresh.SEEDS, estimator=parameters,
                      actions=ACT, code_sha256=code,
                      python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                      sklearn=sklearn.__version__, results=summarize(arrays))
        with log.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
    archive = json.loads(log.read_text(encoding="utf-8"))
    _check(archive["npz_sha256"] == digest(path) and archive["manifest_sha256"] == MANIFEST
           and tuple(archive["actions"]) == ACT, "Different archive")
    with np.load(path, allow_pickle=False) as data:
        arrays = dict(data)
    _check(archive["results"] == summarize(arrays), "Archived counts differ")
    if refit:
        replay = fit(records, workers)
        _check(replay.keys() == arrays.keys(), "Different output roster")
        for key in arrays:
            np.testing.assert_array_equal(replay[key], arrays[key], err_msg=key)
    return {s: {k: v["hits"] for k, v in row["comparisons"].items()}
            for s, row in archive["results"].items()}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dest", type=Path, default=OUT)
    cli.add_argument("--records", type=Path, default=fresh.RECORDS)
    cli.add_argument("--workers", type=int, default=2)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--refit", action="store_true")
    print(json.dumps(run(**vars(cli.parse_args())), indent=2))
