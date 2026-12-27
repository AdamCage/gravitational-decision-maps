"""Apply the registered joint checks without selecting a tariff on evaluation images."""
from . import design as d


def passes(c,margin):
    return c["utility_pp"]>=margin and c["ci95_pp"][0]>0 and c["paired2_ci95_pp"][0]>0


def checks(main,clean=None):
    rows = main["contrasts"]
    fixed = {name:passes(rows[name],.5) for name in ("full","context","raw")}
    if clean is not None:
        raw = clean["contrasts"]["raw"]
        fixed["clean"] = 1000*(raw["losses"]-raw["wins"]) <= 3*clean["frames"]
    purchase = {name:passes(rows[name],.25) for name in ("b0","global3")}
    rules = {name:passes(rows[name],.25) for name in ("v2_1","v2_8","mae_1","mae_8")}
    criteria = dict(fixed=fixed,purchase=purchase,rules=rules)
    return dict(criteria=criteria,passed={k:all(v.values()) for k,v in criteria.items()})


def combined(results):
    groups = {}
    for family,src,panel in (("simulation",d.TASKS,"main"),("measurement",d.PHYSICAL,"meter")):
        tasks = {s:checks(results[s+"_"+panel],results[s+"_clean"] if panel=="main" else None)
                 for s in src}
        groups[family] = dict(tasks=tasks,passed={k:all(r["passed"][k] for r in tasks.values())
                              for k in ("fixed","purchase","rules")})
    return groups
