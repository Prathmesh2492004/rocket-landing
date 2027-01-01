"""Draw runs/<name>/log.csv as an SVG.   py -3.14 plot_training.py [wind]"""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).parent
W, H, L, R, T, B = 760, 380, 52, 160, 44, 46


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "wind"
    rows = list(csv.DictReader(open(HERE / "runs" / name / "log.csv")))
    xmax = float(rows[-1]["frames"]) / 1e6
    x = lambda m: L + m / xmax * (W - L - R)
    y = lambda v: H - B - v * (H - T - B)
    series = [("val_success", "#c8501e", "Lands full-difficulty", "starts"), ("difficulty", "#1f6fae", "Training difficulty", "")]
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="Segoe UI, sans-serif" font-size="13" fill="#12293d">',
         f'<rect width="{W}" height="{H}" fill="#fff"/><text x="{L}" y="24" font-size="16" font-weight="600">Learning to land: success rises as starts get harder</text>']
    for v in (0, 0.25, 0.5, 0.75, 1):
        o.append(f'<line x1="{L}" x2="{W - R}" y1="{y(v)}" y2="{y(v)}" stroke="#dfe7eb"/><text x="{L - 8}" y="{y(v) + 4}" text-anchor="end">{v:.0%}</text>')
    tick = next(t for t in (1, 2, 5, 10, 20, 50, 100, 200) if xmax / t <= 7)
    for m in range(0, int(xmax) + 1, tick):
        o.append(f'<text x="{x(m):.1f}" y="{H - B + 18}" text-anchor="middle">{m}</text>')
    o.append(f'<text x="{(L + W - R) / 2}" y="{H - 8}" text-anchor="middle">Simulated steps (millions)</text>')
    ends = []
    for key, col, *label in series:
        p = [(x(float(r["frames"]) / 1e6), y(float(r[key]))) for r in rows if r[key] != ""]
        o.append(f'<polyline fill="none" stroke="{col}" stroke-width="2" points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in p)}"/>')
        ends.append([p[-1][1], col, label])
    ends.sort(key=lambda e: e[0])
    if ends[1][0] - ends[0][0] < 40:
        ends[1][0] = ends[0][0] + 40
    for yy, col, (a, b) in ends:
        o.append(f'<text x="{W - R + 8}" y="{yy + 4:.1f}" fill="{col}">{a}<tspan x="{W - R + 8}" dy="16">{b}</tspan></text>')
    out = HERE / "results" / "training.svg"
    out.write_text("\n".join(o) + "\n</svg>\n", encoding="utf8")
    print("wrote", out)


if __name__ == "__main__":
    main()
