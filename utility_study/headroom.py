"""Post hoc upper bound for repricing the five *fixed* budget-specific policies."""
import argparse
import numpy as np

from drift_study import lock, experiment as old, sources
from physical_study.audit import _equal, _require
from . import design as d, experiment as ex, table, outcomes, extension as e
from . import extension_outcomes as follow

FILE = table.BASE/"headroom.json"


def bounds(counts, n):
    """counts[...,j] gives correct answers from the action selected at budget j."""
    c = np.asarray(counts)
    _require(c.ndim==3 and c.shape[-1]==len(d.BUDGETS) and c.dtype.kind in "iu"
             and c.size>0 and n>0 and c.max()<=n and c.min()>=0, "Invalid hits")
    c = c.astype(np.int64)
    gain = c-c[...,:1]
    result = []
    for price in d.PRICES:
        net = gain-price*np.array(d.BUDGETS)
        best = net.argmax(-1)
        result.append(dict(price=price,upper_pp=float(100*net.max(-1).mean()/n),
                           net=float(net.max(-1).sum()),windows=int(np.count_nonzero(best)),
                           probes=int(np.array(d.BUDGETS)[best].sum())))
    return result


def detail(a,y):
    i,j = np.indices(y.shape[:2])
    hits = (a["pred"]==y[:,:,None,:]).sum(-1)
    def correct(k):
        return hits[i,j,a["mode/"+k]]
    c = np.stack([correct("b"+str(b)) for b in d.BUDGETS],axis=-1)
    results = bounds(c,y.shape[-1])
    for ix,r in enumerate(results):
        name = f"active{ix}"
        cost = a["cost/"+name]
        actual = correct(name)
        _require(np.array_equal(actual,c[i,j,np.searchsorted(d.BUDGETS,cost)])
                 and (actual-c[:,:,0]-r["price"]*cost).sum()<=r["net"], "Invalid upper bound")
    paid = a["cost/active1"]>0
    diff = correct("active1")-correct("b0")
    groups = {}
    for state in np.unique(a["states"]):
        m = a["states"]==state
        groups[str(state)] = dict(windows=int(m.sum()),probes=int(a["cost/active1"][m].sum()),
                                  active1_minus_b0=int(diff[m].sum()),
                                  b0_minus_full=int((correct("b0")-correct("full"))[m].sum()))
    return dict(budgets=results,free_action_ceiling=int((hits.max(2)-c[:,:,0]).sum()),
                by_state=groups,paid_outcomes=[int(((np.sign(diff)==k)&paid).sum()) for k in (1,0,-1)])


def report():
    targets = outcomes._targets(outcomes.OUTPUT,False,False)
    results = {}
    for tag in table.KEYS:
        s,p = ex.roster()[tag]
        a,_ = old.read(ex.OUTPUT,tag)
        if p=="meter":
            y = sources.test_targets(s,a["ids"])
        else:
            ids,labels = targets[s]
            _require(np.array_equal(ids,a["ids"].reshape(ids.shape)), "ID order")
            y = labels.reshape(a["ids"].shape)
        results[tag] = detail(a,y)
    a,_ = old.read(e.ROOT,e.TAG)
    with np.load(follow.OUTPUT/"targets.npz",allow_pickle=False) as data:
        _require(np.array_equal(data["ids"],a["ids"].reshape(e.R,-1)), "Follow-up IDs")
        results["followup"] = detail(a,data["labels"].reshape(a["ids"].shape))
    return results


def verify(write=False):
    data = report()
    if write:
        lock.write_json(FILE,data)
    _equal(data,lock.read(FILE),"Post hoc headroom")
    return {k:[round(p["upper_pp"],5) for p in v["budgets"]] for k,v in data.items()}


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write",action="store_true")
    print(verify(**vars(cli.parse_args())))
