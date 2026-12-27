"""Rebuild the retest figure from the reported counts and paired window intervals."""
import argparse
from html import escape
from pathlib import Path

from . import retest_table, table

FILE = Path(__file__).with_name("effects.svg")
INK, GRAY, LINE = "#132D40", "#476073", "#D5E0E7"
TEAL, ORANGE = "#00756C", "#B44922"
NAMES = ("Food-101", "EMNIST", "Devanagari", "Food-101", "EMNIST")


def counts(records, panel, event, method):
    group = [r for r in records.values() if r["panel"] == panel]
    fields = ("tp","fn") if event == "tp" else ("fp","tn")
    entries = [r["detection"][method]["confusion"] for r in group]
    return (sum(c[event] for c in entries), sum(c[k] for c in entries for k in fields))


def render():
    records = retest_table.records()
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="650" '
             'viewBox="0 0 1180 650" role="img" aria-labelledby="title description">',
             '<title id="title">Detecting a change and choosing a repair</title>',
             '<desc id="description">Retest alarms for two rules, with top-1 effects of the second '
             'against two fixed actions. Partial changes and measured classification remain difficult.</desc>',
             '<rect width="1180" height="650" fill="white"/>',
             '<g font-family="Arial, Helvetica, sans-serif">']
    def label(x,y,s,size=16,color=INK,bold=False,anchor="start"):
        parts.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                     f'font-weight="{700 if bold else 400}" fill="{color}">{escape(s)}</text>')
    def line(x1,y1,x2,y2,c=LINE,width=1):
        parts.append(f'<path d="M{x1:.2f} {y1} L{x2:.2f} {y2}" stroke="{c}" stroke-width="{width}"/>')
    def point(x,y,j):
        if j == 0:
            parts.append(f'<circle cx="{x:.2f}" cy="{y}" r="5" fill="{TEAL}"/>')
        else:
            parts.append(f'<rect x="{x-5:.2f}" y="{y-5}" width="10" height="10" fill="{ORANGE}"/>')

    label(32,44,"Detecting a change and choosing a repair",32,bold=True)
    label(32,76,"Paired retest   /   Eight known probes before each window   /   Five fits per task and channel",17,GRAY)
    line(32,99,1148,99,INK,2)
    label(32,137,"A    Alarms by channel condition",21,bold=True)
    label(512,137,"B    Change in top-1 accuracy with V2",21,bold=True)
    line(483,123,483,551)
    label(32,171,"Windows flagged / eligible",15,GRAY)
    for x,s in ((330,"V1"),(448,"V2")):
        label(x,171,s,16,INK,True,"end")
    def section(x,y,s):
        label(x,y,s,13,GRAY,True)
    section(32,209,"TRUE ALARMS")
    section(32,380,"FALSE ALARMS")
    rows = [(243,"Simulated changes","main","tp"), (285,"Partial rewiring","partial","tp"),
            (327,"Low timing resolution","meter","tp"), (414,"Unchanged channel","null","fp"),
            (456,"One impulse, same links","rate","fp"), (498,"High timing resolution","meter","fp")]
    for y,name,p,event in rows:
        label(32,y,name,16)
        for x,m in ((330,"switch"),(448,"v2")):
            hits,n = counts(records,p,event,m)
            label(x,y,f"{hits} / {n}",17,INK,m=="v2","end")
        line(32,y+13,448,y+13)
    for j,(x,s) in enumerate(((519,"V2 minus full repair"),(719,"V2 minus context only"))):
        point(x,166,j)
        label(x+14,171,s,15,GRAY)

    def axis(t):
        return 820 + t*65
    section(512,209,"SIMULATED ERRORS")
    section(512,409,"GPU DURATION")
    for step in range(-2,4):
        x = axis(step)
        line(x,217,x,519,GRAY if not step else LINE,1.6 if not step else 1)
        label(x,542,str(step).replace("-","−"),14,GRAY,anchor="middle")
    label(1114,542,"pp",14,GRAY,anchor="middle")
    for name,key,y in zip(NAMES,table.PRIMARY,(246,303,360,444,501),strict=True):
        label(512,y+5,name,16)
        for j,k in enumerate(("full","context")):
            stats = records[key]["contrasts"][k]
            lo,hi = stats["ci95_pp"]
            if lo < -2.35 or hi > 3.75:
                raise ValueError("Effect interval outside axis")
            color = (TEAL,ORANGE)[j]
            yp = y-10+20*j
            line(axis(lo),yp,axis(hi),yp,color,2.4)
            for x in (axis(lo),axis(hi)):
                line(x,yp-4,x,yp+4,color,1.7)
            point(axis(stats["delta_pp"]),yp,j)
            d = stats["delta_pp"]
            effect = f"{d:+.2f}" if d else "0.00"
            label(1146,yp+5,effect.replace("-","−"),15,color,True,"end")
    line(32,567,1148,567,INK,1.5)
    label(32,596,"95% intervals use 10,000 paired window resamples within fits. Accuracy excludes probe traffic.",16,INK)
    label(32,623,"GPU results use a scale detector on one device. The rewiring test and the single-impulse control are simulations.",15,GRAY)
    return "\n".join(parts+["</g>","</svg>",""])


def verify():
    return render() == FILE.read_text(encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write",action="store_true")
    if cli.parse_args().write:
        FILE.write_text(render(),encoding="utf-8",newline="\n")
    if not verify():
        raise ValueError("Figure differs from the retest")
    print("Verified retest figure")
