"""Descriptive decomposition after unblinding, against the fixed context model."""
from pathlib import Path
import numpy as np
from . import experiment as ex, lock, outcomes, sources, table

FILE = Path(__file__).with_name("breakdown.json")


def report():
    rows = {}
    for tag in table.PRIMARY:
        data, runs = ex.read(ex.DEST, tag)
        source = runs[0]["source"]
        if source == "external":
            with np.load(outcomes.OUTPUT/"targets.npz", allow_pickle=False) as f:
                y = f["labels"].reshape(data["ids"].shape)
        else:
            y = sources.test_targets(source,data["ids"])
        diff = (data["pred/switch"]==y).astype(int) - (data["pred/context"]==y)
        modes = {}
        for i,k in enumerate(ex.MODES):
            mask = data["mode/switch"] == i
            levels = data["diag/switch"][:,:,2][mask]
            modes[k] = dict(windows=int(mask.sum()), net_correct=int(diff[mask].sum()),
                            rms_range=[float(levels.min()),float(levels.max())] if len(levels) else None)
        rows[tag] = dict(by_action=modes, net_correct=int(diff.sum()),
                         coupled_directions=[r["coupled"] for r in runs])
    return rows


if __name__ == "__main__":
    from physical_study.audit import _equal
    if not FILE.exists():
        lock.write_json(FILE,report())
    _equal(report(),lock.read(FILE),"Selection decomposition")
    print("Verified",len(table.PRIMARY),"decompositions")
