"""Post-hoc decomposition in RESULTS.md, restricted to the four v0.51.0 main simulations.

Arrays follow Food-101, EMNIST, Devanagari, Kuzushiji-49. State is used only
to stratify archived outcomes. No threshold is fitted or evaluated here.
"""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np


BASE = Path(__file__).parent
DECISIONS = "7faf5fbf19701f2f74c81c6e77c39e6bd9ab764133024160bdbfe0b89853ba36"
TARGETS = "39936938517922f4aa365c881db27874a1d66010c78b3d02c2d7e086772fb6c6"


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _verified(path, digest):
    raw = path.read_bytes()
    if path.suffix == ".json":
        raw = raw.replace(b"\r\n", b"\n")
    _check(sha256(raw).hexdigest() == digest, f"Unexpected SHA-256 for {path.name}")
    return raw


def verify():
    """Recount gains over full, then check the pooled extrema of free feature 7."""
    manifest = json.loads(_verified(BASE/"decision_hashes.json", DECISIONS))["decisions"]
    stable, changed, context, active = [], [], [], []
    targets = _verified(BASE/"results"/"targets.npz", TARGETS)
    with np.load(BytesIO(targets), allow_pickle=False) as t:
        for source in ("food", "letters", "external", "k49"):
            name = source+"_main.npz"
            raw = _verified(BASE/"decisions"/name, manifest[name])
            with np.load(BytesIO(raw), allow_pickle=False) as a:
                ids = a["ids"]
                _check(ids.shape == (5, 16, 64) and np.array_equal(
                    ids.reshape(5, 1024), t[source+"/ids"]), source+" ID order")
                y = t[source+"/labels"].reshape(ids.shape)
                state, mode = a["states"], a["mode/active3"]
                base = state == 0
                _check(np.all(base.sum(1) == 8) and np.all(mode[base] == 0)
                       and np.all(mode[np.isin(state, (1, 2))] == 1), source+" state routing")
                pred, live = a["pred"], a["live"]
                _check(not a["cost/active3"].any() and np.array_equal(mode, a["mode/b0"])
                       and np.array_equal(live, pred[(*np.indices(mode.shape), mode)]),
                       source+" primary decision")
                full_hits = (pred[:, :, 0] == y).sum(2)
                context_hits = (pred[:, :, 1] == y).sum(2)
                context.append(int((context_hits-full_hits)[~base].sum()))
                active.append(int((live == y).sum()-full_hits.sum()))
                feature = a["free"][..., 7]
                stable.extend(feature[base])
                changed.extend(feature[~base])

    lo, hi = float(np.min(stable)), float(np.max(changed))
    _check(len(stable) == len(changed) == 160 and lo > hi
           and (round(lo, 4), round(hi, 4)) == (-0.0259, -0.0422), "Feature 7 separation")
    _check(context == [65, 51, 66, 51] and active == [67, 51, 66, 51]
           and (sum(context), sum(active)) == (233, 235), "Gain decomposition")
    return dict(stable_windows=len(stable), changed_windows=len(changed),
                stable_min=lo, changed_max=hi, context_on_changed=context, active3=active,
                context_gain=sum(context), active_gain=sum(active), residual=sum(active)-sum(context))


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2, allow_nan=False))
