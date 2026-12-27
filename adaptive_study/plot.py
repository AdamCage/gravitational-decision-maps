"""Paired effects against the same matched control in every row."""
import argparse
import json
from xml.sax.saxutils import escape

from . import table

TARGET = table.BASE / "effects.svg"
GROUPS = (
    ("multiple", "A", "Stable couplings", "2, 3, 4 or 6 simultaneous impulses"),
    ("rewired", "B", "Changed couplings", "Same primary impulses, different secondary responses"),
    ("dense", "C", "Dense noise", "Independent Gaussian noise after calibration"),
    ("fresh", "D", "New measurements", "Host-to-GPU transfer durations on one machine"),
)
TASKS = (("food", "Food-101"), ("letters", "EMNIST Balanced"), ("external", "Devanagari"))


def fmt(value):
    return f"{value:+.2f}".replace("-", "−")


def render():
    scores = table.records()
    vectors = json.loads((table.BASE / "vectors.json").read_bytes())["conditions"]
    ink, muted, grid = "#142D42", "#475F72", "#DFE7EC"
    teal, rust = "#006D68", "#A94220"
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="850" viewBox="0 0 1180 850" role="img" aria-labelledby="title description">',
        '<title id="title">Adaptive recovery gains depend on stable couplings</title>',
        '<desc id="description">Accuracy gains range from 2.60 to 5.98 percentage points under '
        'stable simulated coupling. The effect reverses after rewiring or dense noise. Both new '
        'duration series have intervals crossing zero against the matched control.</desc>',
        '<rect width="1180" height="850" fill="white"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
    ]

    def label(x, y, string, size=17, fill=ink, bold=False, align="start"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" '
                   f'font-weight="{700 if bold else 400}" fill="{fill}">{escape(string)}</text>')

    def line(x1, y1, x2, y2, color, width=1):
        svg.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
                   f'stroke="{color}" stroke-width="{width}"/>')

    def axis(t):
        return round(490 + 31.5 * t, 2)

    label(30, 43, "Adaptive recovery gains depend on stable couplings", 30, bold=True)
    label(31, 75, "AdaptiveScoreRepair compared with the same boosting model without joint error estimation", 19, muted)
    line(30, 95, 1150, 95, ink, 1.5)
    label(36, 124, "Dataset", 16, bold=True)
    label(490, 124, "Change in top-1 accuracy (percentage points)", 16, bold=True, align="middle")
    label(808, 124, "Effect", 16, bold=True, align="end")
    label(840, 124, "95% interval", 16, bold=True)
    label(1140, 124, "MAE reduction", 16, bold=True, align="end")
    for step in range(-8, 9, 2):
        tick = f"{step:+d}".replace("-", "−") if step else "0"
        label(axis(step), 151, tick, 15, muted, align="middle")
    label(1140, 151, "relative, post hoc", 14, muted, align="end")
    y = 164
    for key, letter, group, detail in GROUPS:
        measured = key == "fresh"
        tasks = TASKS[:2] if measured else TASKS
        svg.append(f'<rect x="30" y="{y}" width="1120" height="32" fill="#EBF1F4"/>')
        label(39, y + 22, letter, 17, teal, True)
        label(70, y + 22, group, 17, bold=True)
        label(301, y + 22, detail, 16, muted)
        y += 32
        for step in range(-8, 9, 2):
            line(axis(step), y, axis(step), y + 39 * len(tasks),
                 "#758A97" if step == 0 else grid, 1.7 if step == 0 else 1)
        for task, name in tasks:
            tag = f"fresh_{task}" if measured else f"{task}_{key}"
            contrast = scores[tag]["contrasts"]["context_boost"]
            error = vectors[tag]
            gain = 100 * (1 - error["adaptive"]["mae"] / error["context_boost"]["mae"])
            value = contrast["delta_pp"]
            lo, hi = contrast["ci95_pp"]
            if not -8 <= lo <= value <= hi <= 8:
                raise ValueError(f"{tag} does not fit the figure")
            color = teal if lo > 0 else rust if hi < 0 else muted
            cy = y + 20
            label(39, cy + 6, name)
            line(axis(lo), cy, axis(hi), cy, color, 3)
            for x in (lo, hi):
                line(axis(x), cy - 5, axis(x), cy + 5, color, 2)
            center = axis(value)
            if measured:
                svg.append(f'<rect x="{center-5}" y="{cy-5}" width="10" height="10" stroke="{color}" stroke-width="2.5" fill="white"/>')
            else:
                svg.append(f'<circle cx="{center}" cy="{cy}" r="5.8" fill="{color}"/>')
            label(808, cy + 6, fmt(value), 18, color, True, "end")
            label(840, cy + 6, f"[{fmt(lo)}, {fmt(hi)}]", 17, muted)
            label(1140, cy + 6, fmt(gain) + "%", 17, ink, align="end")
            y += 39
        y += 9
    line(30, y, 1150, y, ink, 1.5)
    label(32, y + 27, "Positive values favor adaptive recovery in both columns. Intervals use 10,000 paired draws of 32-frame blocks within each fit.", 15, muted)
    label(32, y + 51, "Five fits per row. A–C reuse the same 5,120 images per task. D uses 3,840 additional images per task. MAE is mean absolute error.", 15, muted)
    return "\n".join(svg + ["</g>", "</svg>", ""])


def verify():
    if TARGET.read_text(encoding="utf-8") != render():
        raise ValueError("Figure differs from published estimates")
    return True


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    if cli.parse_args().write:
        TARGET.write_text(render(), encoding="utf-8", newline="\n")
    print("Verified figure", verify())
