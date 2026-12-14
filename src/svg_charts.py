"""
Draw the two README charts as small, sharp SVG files from the saved results.

Run after train_model.py:  python src/svg_charts.py
"""
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "outputs"
NAVY, GREY, GRID = "#1F3A5F", "#8a8a8a", "#e5e5e5"
FONT = 'font-family="Arial,Helvetica,sans-serif"'


def svg(w, h, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
            f'viewBox="0 0 {w} {h}" {FONT} font-size="12">'
            f'<rect width="{w}" height="{h}" fill="white"/>{body}</svg>')


def drivers_chart():
    odds = pd.read_csv(OUT / "odds_ratios.csv", index_col=0)
    sig = odds[odds["p_value"] < 0.05].sort_values("odds_ratio")
    left, top, row, width, xmax = 210, 50, 26, 420, 10.5
    h = top + row * len(sig) + 50
    x = lambda v: left + v / xmax * width
    b = [f'<text x="{left + width / 2}" y="22" text-anchor="middle" font-size="15" '
         f'font-weight="bold">What drives late shipments (p &lt; 0.05)</text>']
    for t in range(0, 11, 2):
        b.append(f'<line x1="{x(t)}" y1="{top - 10}" x2="{x(t)}" y2="{h - 45}" stroke="{GRID}"/>'
                 f'<text x="{x(t)}" y="{h - 30}" text-anchor="middle">{t}</text>')
    b.append(f'<line x1="{x(1)}" y1="{top - 10}" x2="{x(1)}" y2="{h - 45}" '
             f'stroke="{GREY}" stroke-dasharray="4 3"/>')
    for i, (name, r) in enumerate(sig.iterrows()):
        y = top + i * row
        b.append(f'<text x="{left - 10}" y="{y + 4}" text-anchor="end">{name}</text>'
                 f'<line x1="{x(r.ci_low)}" y1="{y}" x2="{x(r.ci_high)}" y2="{y}" '
                 f'stroke="{NAVY}" stroke-width="2"/>'
                 f'<circle cx="{x(r.odds_ratio)}" cy="{y}" r="5" fill="{NAVY}"/>')
    b.append(f'<text x="{left + width / 2}" y="{h - 10}" text-anchor="middle">'
             f'Odds ratio (above 1 = more likely to be late)</text>')
    (OUT / "late_drivers_odds_ratios.svg").write_text(svg(left + width + 30, h, "".join(b)))


def expedite_chart():
    t = pd.read_csv(OUT / "expedite_tradeoff.csv")
    left, top, w, h, ymax = 60, 45, 440, 240, 200
    x = lambda v: left + v / 50 * w
    y = lambda v: top + h - v / ymax * h
    b = [f'<text x="{left + w / 2}" y="22" text-anchor="middle" font-size="15" '
         f'font-weight="bold">Expedite plan: model vs. random choice</text>']
    for v in range(0, 201, 50):
        b.append(f'<line x1="{left}" y1="{y(v)}" x2="{left + w}" y2="{y(v)}" stroke="{GRID}"/>'
                 f'<text x="{left - 8}" y="{y(v) + 4}" text-anchor="end">{v}</text>')
    for v in range(0, 51, 10):
        b.append(f'<text x="{x(v)}" y="{top + h + 18}" text-anchor="middle">{v}%</text>')
    for col, color, dash, label, ly in [
            ("late_caught_model", NAVY, "", "Pick by model risk score", 60),
            ("late_caught_random", GREY, ' stroke-dasharray="6 4"', "Pick at random", 80)]:
        pts = " ".join(f"{x(p)},{y(v)}" for p, v in zip(t.expedite_top_pct, t[col]))
        b.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.5"{dash}/>')
        b += [f'<circle cx="{x(p)}" cy="{y(v)}" r="4" fill="{color}"/>'
              for p, v in zip(t.expedite_top_pct, t[col])]
        b.append(f'<line x1="{left + 15}" y1="{ly}" x2="{left + 40}" y2="{ly}" stroke="{color}" '
                 f'stroke-width="2.5"{dash}/><text x="{left + 48}" y="{ly + 4}">{label}</text>')
    b.append(f'<text x="{left + w / 2}" y="{top + h + 40}" text-anchor="middle">'
             f'% of orders expedited</text>'
             f'<text transform="rotate(-90)" x="{-(top + h / 2)}" y="16" text-anchor="middle">'
             f'Late shipments caught</text>')
    (OUT / "expedite_tradeoff.svg").write_text(svg(left + w + 30, top + h + 55, "".join(b)))


if __name__ == "__main__":
    drivers_chart()
    expedite_chart()
    print("Wrote SVG charts to", OUT)
