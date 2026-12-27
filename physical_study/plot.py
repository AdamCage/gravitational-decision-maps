"""Build a dependency-free SVG from the two main studies' registered contrasts."""
import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape

BASE = Path(__file__).parent
LAYOUT = (
    (139, "Food-101", "Host to GPU", "food_h2d"),
    (205, "EMNIST", "Host to GPU", "letters_h2d"),
    (271, "Food-101", "GPU to host", "food_d2h"),
    (337, "EMNIST", "GPU to host", "letters_d2h"),
    (441, "7 taps", "Matched", "arof_7_matched"),
    (507, "7 taps", "Ordered", "arof_7_ordered"),
    (573, "21 taps", "Matched", "arof_21_matched"),
    (639, "21 taps", "Ordered", "arof_21_ordered"),
)


def make():
    ink, muted, green, purple = "#152e42", "#4d6477", "#006e64", "#70359b"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="760" viewBox="0 0 1120 760" role="img" aria-labelledby="title desc">',
           '<title id="title">Effect of paired score repair on top-1 accuracy</title>',
           '<desc id="desc">The correction improves raw duration decoding. It loses to the selected control on both primary duration tasks and the main optical replay.</desc>',
           '<rect width="1120" height="760" fill="white"/>',
           '<g font-family="Arial, Helvetica, sans-serif">']
    def label(x,y,s,size=16,color=ink,weight=400,anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{color}" font-weight="{weight}">{escape(s)}</text>')
    def line(x1,y1,x2,y2,c,w=1):
        svg.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{w}"/>')
    def axis(t):
        return round(553+15.2*t,2)
    label(26,35,"Paired score repair",26,ink,700)
    label(26,64,"Change in top-1 accuracy, percentage points",17,muted)
    for x,title,c in [(635,"vs raw decoding",green),(835,"vs validation winner",purple)]:
        line(x,33,x+30,33,c,3)
        if c==green:
            svg.append(f'<circle cx="{x+15}" cy="33" r="5" fill="{c}"/>')
        else:
            svg.append(f'<rect x="{x+10}" y="28" width="10" height="10" fill="{c}"/>')
        label(x+42,39,title,17,c,700)
    for v in range(-20,21,5):
        x = axis(v)
        label(x,95,f"{v:+d}" if v else "0",14,muted,anchor="middle")
        line(x,108,x,678,"#7e94a5" if v==0 else "#e1e9ed",2 if v==0 else 1)
    label(889,95,"Effect   [95% interval]",15,muted,700)
    for y,header in [(107,"A     Direct duration measurements   /   5,120 test images per dataset"),
                     (409,"B     Radio-over-fiber replay   /   5,600 EMNIST test images")]:
        svg.append(f'<rect x="22" y="{y}" width="1076" height="29" fill="#ecf2f5"/>')
        label(31,y+20,header,15,ink,700)
    for y,title,sub,tag in LAYOUT:
        radio = tag.startswith("arof")
        folder = "radio_results" if radio else "duration_results"
        intervals = "paired2_ci95_pp" if radio else "ci95_pp"
        data = json.loads((BASE/folder/(tag+".json")).read_bytes())
        label(32,y+22,title,18,ink,700)
        label(32,y+43,sub,15,muted)
        for i,(name,c) in enumerate((("raw",green),("selected",purple))):
            item = data["contrasts"][name]
            a,b = item[intervals]
            value = item["delta_pp"]
            if not -20<=a<=value<=b<=20:
                raise ValueError(f"Invalid axis range for {tag}")
            cy = y+17+i*23
            line(axis(a),cy,axis(b),cy,c,2.4)
            for x in (axis(a),axis(b)):
                line(x,cy-5,x,cy+5,c,1.8)
            if i==0:
                svg.append(f'<circle cx="{axis(value)}" cy="{cy}" r="5.3" fill="{c}" stroke="white" stroke-width="1"/>')
            else:
                svg.append(f'<rect x="{axis(value)-5}" y="{cy-5}" width="10" height="10" fill="{c}" stroke="white" stroke-width="1"/>')
            label(947,cy+5,f"{value:+.2f}",16,c,700,"end")
            label(959,cy+5,f"[{a:+.2f}, {b:+.2f}]",15,c)
        if y not in (337,639):
            line(26,y+61,1094,y+61,"#edf1f3")
    line(26,696,1094,696,"#b5c8cf")
    label(30,719,"Positive values favor PairedScoreRepair. Paired bootstrap within fitted groups, 10,000 draws.",15,muted)
    label(30,741,"A uses 32-frame blocks on one computer. B uses whole recordings from one setup. Replays share the same traces.",15,muted)
    return "\n".join(svg+['</g>', '</svg>', ''])


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    path = BASE/"effects.svg"
    if cli.parse_args().check:
        if path.read_text(encoding="utf-8")!=make():
            raise ValueError("Stale effect plot")
    else:
        path.write_text(make(),encoding="utf-8",newline="\n")
