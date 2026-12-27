"""Verify label-blind adaptive decisions, then optionally check a scored contrast.

The archive audit checks stored validation finalists and their ordering. It
does not certify training, unrecorded alternatives, or serialized model sizes
for adaptive and the three boosted controls. Verification never loads targets.
"""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from paired_study.verify_external import LIMIT
from physical_study.audit import _classes, _equal, _object, _primary, _require
from physical_study.check_meter import _methods as _old_methods


CLASSES = {"food": 101, "letters": 47, "external": 46}
# Original test partition bounds, before exclusions for duplicate images.
ID_LIMIT = {"food": 25250, "letters": 18800, "external": 13800}
EXTRA = ("mad_reject", "hist_score", "hist_teacher", "context_boost")
TEST_ONLY = {"raw", "selected", "clean", "clean_adaptive", "adaptive",
             "axes_model", "no_context", "ungated", "regression"}


def _integer(a, name, shape=None):
    a = np.asarray(a)
    _require(a.ndim == 2 and a.size and a.dtype.kind in "iu" and a.min() >= 0
             and int(a.max()) <= np.iinfo(np.int64).max and (shape is None or a.shape == shape),
             f"Invalid {name} matrix")
    return a


def _blocks(a, shape):
    blocks = _integer(a, "blocks", shape).astype(np.int64, copy=False)
    # Block IDs can restart in each replicate or continue globally.
    starts = np.flatnonzero(np.r_[True, blocks[0, 1:] != blocks[0, :-1]])
    counts = np.diff(np.r_[starts, shape[1]])
    _require(len(starts) % 2 == 0 and not np.ptp(counts), "Need even, equal-sized blocks")
    template = np.repeat(np.arange(len(starts)), counts[0])
    _require(np.all(blocks - blocks[:, :1] == template), "Nonconsecutive or misaligned blocks")
    return blocks


def _budget(table, d):
    _require(type(table) is dict and tuple(table)[-len(EXTRA):] == EXTRA,
             "Missing or out-of-order adaptive controls")
    count = table["profile"]["config"]["profiles"]
    _require(type(count) is int and 0 <= count <= d, "Invalid profile count")
    _old_methods({k: row for k, row in table.items() if k not in EXTRA}, count, d)
    _equal(8, table["mad_reject"]["bytes"], "mad_reject.bytes")
    radius = table["mad_reject"]["config"]["radius"]
    _require(type(radius) in (float, int) and radius in (2.5, 3., 3.5, 4., 4.5, 5., 6., 8., 12.),
             "Unregistered MAD radius")
    for name in EXTRA[1:]:
        size = table[name]["bytes"]
        _require(type(size) is int and size > 0, f"Invalid reported bytes for {name}")
    return count


def _check_run(run, i, val, test, d):
    table = run["methods"]
    count = _budget(table, d)
    roster = set(table)
    _require(set(val) == roster | {"teacher", "adaptive"}, "Wrong validation roster")
    _require(set(test) == (roster - {"identity"}) | TEST_ONLY, "Wrong test roster")
    if not count:
        _require(np.array_equal(val["student"][i], val["identity"][i])
                 and np.array_equal(test["student"][i], test["raw"][i]),
                 "Empty-bank student must return raw decisions")
    adaptive = run["adaptive"]
    # An over-budget model fails the study criterion but is still auditable.
    _require(type(adaptive["bytes"]) is int and adaptive["bytes"] > 0,
             "Invalid adaptive parameter size")
    eligible = {}
    for name, row in {**table, "adaptive": adaptive}.items():
        hits = int(np.count_nonzero(val[name][i] == val["teacher"][i]))
        _equal(hits, row["hits"], f"Run {i} validation hits for {name}")
        # The predecessor profile is a comparator in this study.
        if name != "adaptive" and row["bytes"] <= LIMIT:
            eligible[name] = (hits, -row["bytes"])
    winner = max(eligible, key=eligible.get)
    _require(run["selected"] == winner, f"Run {i} validation selection")
    expected = test["raw" if winner == "identity" else winner][i]
    _require(np.array_equal(expected, test["selected"][i]), f"Run {i} selected predictions")
    return winner


def _check(report, data):
    _require(len(data.files) == len(set(data.files)), "Duplicate NPZ member")
    _require("labels" not in data.files and "labels" not in report, "Unexpected test labels")
    _require(report["source"] in CLASSES, "Unknown source")
    d = CLASSES[report["source"]]
    ids = _integer(data["ids"], "ids")
    _require(int(ids.max()) < ID_LIMIT[report["source"]], "Test ID outside source partition")
    _require(np.unique(ids).size == ids.size, "Repeated test ID")
    _blocks(data["blocks"], ids.shape)
    runs = report["runs"]
    _require(type(runs) is list and len(runs) == len(ids), "Run count mismatch")
    val = _classes(data, "val/", (len(ids), 256), d)
    test = _classes(data, "test/", ids.shape, d)
    selected = [_check_run(run, i, val, test, d) for i, run in enumerate(runs)]
    mask = data["abstain"]
    _require(mask.dtype == np.bool_ and mask.shape == ids.shape, "Invalid abstention mask")
    _require(np.array_equal(test["adaptive"][mask], test["raw"][mask]),
             "Abstention changed the raw decision")
    return dict(rows=ids.size, replicates=len(ids), selected=selected)


def verify(path):
    """Audit one JSON and its same-stem NPZ without accessing any test labels."""
    try:
        path = Path(path)
        _require(path.suffix == ".json", "Expected a JSON report")
        report = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_object)
        _require(type(report) is dict and {"tag", "kind", "condition", "source", "runs",
                                          "decisions_sha256"} <= report.keys(), "Incomplete report")
        with path.with_suffix(".npz").open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
            _require(report["decisions_sha256"] == digest, "Decision archive SHA-256 mismatch")
            file.seek(0)
            with np.load(file, allow_pickle=False) as data:
                return _check(report, data)
    except (AttributeError, KeyError, IndexError, TypeError, OverflowError,
            BadZipFile, OSError, EOFError) as exc:
        raise ValueError(f"Invalid adaptive archive: {exc}") from exc


def check_contrast(adaptive, selected, labels, blocks, contrast):
    """Check paired changes and both 10,000-draw intervals after unblinding."""
    y = _integer(labels, "labels")
    a = _integer(adaptive, "adaptive", y.shape)
    b = _integer(selected, "selected", y.shape)
    blocks = _blocks(blocks, y.shape)
    required = {"delta_pp", "ci95_pp", "paired2_ci95_pp", "wins", "losses"}
    _require(type(contrast) is dict and required <= contrast.keys(), "Incomplete contrast")
    diff = (a == y).astype(np.int8) - (b == y)
    wins, losses = int((diff > 0).sum()), int((diff < 0).sum())
    changed = int((a != b).sum())
    checks = dict(wins=wins, losses=losses, changed=changed,
                  wrong_to_wrong=changed - wins - losses,
                  by_replicate_pp=(100. * diff.sum(axis=1) / y.shape[1]).tolist())
    for name, expected in checks.items():
        if name in contrast:
            _equal(expected, contrast[name], name)
    # The independent bootstrap calls its first decision column "profile".
    _primary(y, {"profile": a, "selected": b}, blocks, contrast)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("reports", nargs="+", type=Path)
    for path in cli.parse_args().reports:
        print(json.dumps(dict(path=str(path), **verify(path)), allow_nan=False))
