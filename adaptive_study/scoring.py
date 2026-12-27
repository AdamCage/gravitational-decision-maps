"""Score already committed adaptive decisions against caller-aligned targets."""
import json
from pathlib import Path

import numpy as np

from paired_study.verify_external import LIMIT
from physical_study.stats import summarize
from . import audit


PRIMARY = ("raw", "selected", "profile")
EVENTS = (0, 1, 2, 3, 4, 6)


def _summary(pred, y, blocks):
    # The frozen bootstrap routine names the reference "profile". Keep its
    # predecessor under a temporary alias, then restore both public names.
    rename = {"profile": "legacy", "adaptive": "profile"}
    inverse = {v: k for k, v in rename.items()}
    columns = {rename.get(k, k): p.ravel() for k, p in pred.items()}
    replicate = np.repeat(np.arange(len(y)), y.shape[1])
    summary = summarize(columns, y.ravel(), blocks.ravel(), replicate)
    for key in ("accuracy", "contrasts"):
        summary[key] = {inverse.get(k, k): v for k, v in summary[key].items()}
    for name in PRIMARY:
        audit.check_contrast(pred["adaptive"], pred[name], y, blocks, summary["contrasts"][name])
    return summary


def _gate(contrasts, n, lost, size):
    """Apply the registered thresholds to integer counts before any rounding."""
    gate = {}
    for name in PRIMARY:
        c = contrasts[name]
        gate[name] = (100 * (c["wins"] - c["losses"]) >= n
                      and c["ci95_pp"][0] > 0 and c["paired2_ci95_pp"][0] > 0)
    gate["clean"] = 1000 * lost <= 3 * n
    gate["memory"] = size <= LIMIT
    return gate


def _subgroups(events, pred, y, abstain):
    if events is None:
        return {}
    if (events.shape != y.shape or events.dtype.kind not in "iu"
            or not np.isin(events, EVENTS).all()):
        raise ValueError("Invalid event counts or alignment")
    groups = {}
    for k in EVENTS:
        mask = events == k
        n = int(mask.sum())
        if not n:
            continue
        hits = {key: int(np.count_nonzero(p[mask] == y[mask])) for key, p in pred.items()}
        groups[str(k)] = dict(
            rows=n,
            accuracy={name: correct / n for name, correct in hits.items()},
            delta_pp={name: 100. * (hits["adaptive"] - hits[name]) / n for name in PRIMARY},
            abstain_rate=float(abstain[mask].mean()),
        )
    return groups


def score(path, labels):
    """Evaluate one audited JSON/NPZ pair. Labels follow the stored test IDs.

    The caller binds the true labels to those IDs. Accept either an aligned
    matrix or its row-major flattening. Accuracy, agreement and abstention
    rates are fractions. All contrasts are adaptive minus comparator in pp.
    Clean loss uses the opposite sign, clean minus clean_adaptive in pp.
    """
    path = Path(path)
    checked = audit.verify(path)
    report = json.loads(path.read_text(encoding="utf-8"))
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as data:
        blocks = data["blocks"]
        pred = {key[5:]: data[key] for key in data.files if key.startswith("test/")}
        abstain = data["abstain"]
        events = data["events"] if "events" in data.files else None
    y = np.asarray(labels)
    if (y.shape not in (blocks.shape, (blocks.size,)) or y.dtype.kind not in "iu"
            or y.min() < 0 or int(y.max()) >= audit.CLASSES[report["source"]]):
        raise ValueError("Expected integer test labels aligned with the stored test IDs")
    y = y.reshape(blocks.shape)
    subgroups = _subgroups(events, pred, y, abstain)
    result = _summary(pred, y, blocks)
    lost = int((pred["clean"] == y).sum()) - int((pred["clean_adaptive"] == y).sum())
    size = max(run["adaptive"]["bytes"] for run in report["runs"])
    gate = _gate(result["contrasts"], y.size, lost, size)
    result.update(
        agreement={name: float((p == pred["clean"]).mean()) for name, p in pred.items()},
        abstain_rate=float(abstain.mean()),
        clean_loss_pp=100. * lost / y.size,
        max_adaptive_bytes=size,
        selected=checked["selected"],
        subgroups=subgroups,
        gate=gate,
        passed=all(gate.values()),
    )
    return result
