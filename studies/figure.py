"""Draw the README figure from results/gate_study.json, as SVG with no plotting library.

    python -m studies.figure          write docs/gates.svg
    python -m studies.figure --check  fail if it is out of date
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "gates.svg"
SERIES = [("old_point_estimate", "point estimate (old rule)", "#eb6834"),
          ("interval_auc_and_log_loss", "interval gate", "#2a78d6")]
INK, MUTED, GRID = "#1a1a19", "#62615d", "#e4e3df"
WIDTH, HEIGHT, PANEL, TOP, PLOT, LEFT, GAP = 860, 340, 240, 100, 180, 52, 30


def text(x, y, content, size=12, fill=MUTED, anchor="middle", weight="normal"):
    return (f'<text x="{x:g}" y="{y:g}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}">{content}</text>')


def draw(study):
    rows, margin = study["results"], study["config"]["gate"]["log_loss_margin"]
    targets = study["config"]["sampling"]["targets"]
    low, high = min(targets), max(targets)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" '
             'font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif" role="img" '
             'aria-label="Pass rate of the old point-estimate rule and the interval gate">',
             f'<rect width="{WIDTH}" height="{HEIGHT}" rx="8" fill="#fcfcfb"/>',
             text(LEFT, 28, "How often each rule passes a candidate (synthetic data)", 16, INK, "start",
                  "600")]
    x_legend = LEFT
    for _, label, colour in SERIES:
        parts.append(f'<rect x="{x_legend}" y="43" width="16" height="3" rx="1.5" fill="{colour}"/>')
        parts.append(text(x_legend + 22, 49, label, 12, INK, "start"))
        x_legend += 190
    parts.append(text(x_legend, 49, f"dashed: the margin, {margin} (passing here or right of it is wrong)",
                      12, MUTED, "start"))
    for k, holdout in enumerate(study["config"]["sampling"]["holdout_rows"]):
        x0 = LEFT + k * (PANEL + GAP)

        def x(v, x0=x0):
            return x0 + (v - low) / (high - low) * PANEL

        def y(v):
            return TOP + (1 - v) * PLOT

        parts.append(text(x0 + PANEL / 2, TOP - 14, f"{holdout:,} holdout rows", 13, INK, weight="600"))
        for tick in (0, 0.25, 0.5, 0.75, 1):
            parts.append(f'<line x1="{x0}" x2="{x0 + PANEL}" y1="{y(tick):g}" y2="{y(tick):g}" '
                         f'stroke="{GRID}"/>')
            if k == 0:
                parts.append(text(x0 - 8, y(tick) + 4, f"{tick:.0%}", anchor="end"))
        parts.append(f'<line x1="{x(margin):g}" x2="{x(margin):g}" y1="{TOP}" y2="{TOP + PLOT}" '
                     f'stroke="{MUTED}" stroke-dasharray="4 3"/>')
        for tick in (0.0, 0.005, 0.01):
            parts.append(text(x(tick), TOP + PLOT + 18, f"{tick:g}"))
        panel = [r for r in rows if r["holdout_rows"] == holdout]
        for key, label, colour in SERIES:
            points = [(x(t), y(r["pass_rate"][key]), r["pass_rate"][key]) for t, r in
                      zip(targets, panel, strict=True)]
            path = " ".join(f"{px:.1f},{py:.1f}" for px, py, _ in points)
            parts.append(f'<polyline points="{path}" fill="none" stroke="{colour}" stroke-width="2" '
                         'stroke-linejoin="round"/>')
            for t, (px, py, rate) in zip(targets, points, strict=True):
                parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4" fill="{colour}" stroke="#fcfcfb" '
                             f'stroke-width="2"><title>{label}: rise {t:g}, passed {rate:.1%}</title>'
                             '</circle>')
    parts.append(text(WIDTH / 2, HEIGHT - 14, "candidate's true rise in log loss over the champion"))
    return "\n".join([*parts, "</svg>"]) + "\n"


def main():
    svg = draw(json.loads((ROOT / "results" / "gate_study.json").read_text()))
    if "--check" in sys.argv:
        if not OUT.exists() or OUT.read_text() != svg:
            sys.exit("docs/gates.svg is out of date: run python -m studies.figure")
    else:
        OUT.write_text(svg)


if __name__ == "__main__":
    main()
