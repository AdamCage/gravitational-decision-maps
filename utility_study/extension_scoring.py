"""Prespecified K49 contrasts. No file access or model fitting."""
import numpy as np

from . import design as d, extension_stats as stats, scoring

CONTROLS = ("stump","ridge","direct")
SHAPE = (stats.REPEATS,d.W)


def _passes(row, minimum):
    return (row["utility_pp"]>=minimum and row["ci95_pp"][0]>0
            and row["fits_ci95_pp"][0]>0)


def score(a,y):
    if (y.shape!=SHAPE+(64,) or y.dtype.kind not in "iu" or y.min()<0 or y.max()>=49
            or a["pred"].shape!=SHAPE+(3,64) or a["pred"].dtype!=np.uint8
            or a["pred"].max()>=49):
        raise ValueError("Check payload classes")
    rows,cols = np.indices(SHAPE)
    hits = (a["pred"]==y[:,:,None,:]).sum(3)
    unique,idx,support = np.unique(y.ravel(),return_inverse=True,return_counts=True)
    names = (*scoring.NAMES,*CONTROLS)
    answers,summary = {},{}
    for k in names:
        m,c = a["mode/"+k],a["cost/"+k]
        if (m.shape!=SHAPE or c.shape!=SHAPE or m.dtype!=np.uint8 or m.max()>2
                or c.dtype!=np.uint8 or not np.isin(c,d.BUDGETS).all()
                or (k in CONTROLS and c.any())):
            raise ValueError("Invalid mode or cost")
        answers[k] = a["pred"][rows,cols,m]
        ok = (answers[k]==y).ravel()
        count,probes = int(ok.sum()),int(c.sum())
        recall = np.bincount(idx[ok],minlength=len(unique))/support
        summary[k] = dict(correct=count,probes=probes,accuracy=count/y.size,
                          throughput=count/(y.size+probes),balanced_accuracy=float(recall.mean()),
                          modes=scoring._counts(m,range(3)),budgets=scoring._counts(c,d.BUDGETS))

    prices = []
    for i,price in enumerate(d.PRICES):
        k = f"active{i}"
        m,c = a["mode/"+k],a["cost/"+k]
        refs = (*scoring.MODES,"b0",f"global{i}",*CONTROLS)
        contrasts = {r:stats.compare(answers[k],answers[r],y,c,a["cost/"+r],price) for r in refs}
        diag = scoring._diagnostics(m.ravel(),c.ravel(),a["mode/b0"].ravel(),hits.reshape(-1,3),
                                    a["values"].reshape(-1,5),a["gains"].reshape(-1,5,3),
                                    a["mean_gain"].reshape(-1,3),64)
        prices.append(dict(price=price,utility=100.*(summary[k]["correct"]-price*int(c.sum()))/y.size,
                           contrasts=contrasts,changed_modes=int((m!=a["mode/b0"]).sum()),
                           diagnostics=diag))
    cheap = prices[d.PRICES.index(1/16)]["contrasts"]
    primary = prices[d.PRICES.index(1.)]["contrasts"]
    gates = dict(positive_at_sixteenth=_passes(cheap["b0"],0.) and cheap["b0"]["utility_pp"]>0,
                 quarter_at_sixteenth=all(_passes(cheap[k],.25) for k in ("b0","global1")),
                 fixed_at_one=all(_passes(primary[k],.5) for k in scoring.MODES),
                 controls_at_one=all(_passes(primary[k],.25) for k in CONTROLS))
    return dict(frames=y.size,classes_present=len(unique),windows=rows.size,
                summary=summary,prices=prices,gates=gates,oracle_correct=int(hits.max(2).sum()))
