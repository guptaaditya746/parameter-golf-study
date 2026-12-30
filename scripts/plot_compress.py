"""Chart: stored size against score for each compression arm of the official baseline replica.

Reads results/compress_official.json and writes docs/figures/compress_official.svg (standard library only).
"""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]


def draw(report):
    arms = [a for a in report["arms"] if a["floor"] == "official"]  # the floor changes nothing (< 0.00001)
    cap = report["cap"]
    xs = [a["total_bytes"]["brotli"] / 1e6 for a in arms]
    ys = [a["bpb"] for a in arms]
    x0, x1, y0, y1 = 8.5, 17.0, 1.20, 1.36
    def X(v):
        return 90 + 760 * (v - x0) / (x1 - x0)
    def Y(v):
        return 330 - 240 * (min(v, y1) - y0) / (y1 - y0)
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="950" height="420" viewBox="0 0 950 420">',
           '<title>Stored size against bits per byte for each compression arm</title>',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="sans-serif" font-size="14" fill="#192635">']
    def text(x, y, s, anchor="start", size=14, color="#192635"):
        out.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" fill="{color}">{s}</text>')
    text(24, 34, "Compressing one trained model: size against score", size=22)
    text(24, 58, "Official baseline replica, 13,780 steps, one seed. Lower is better. Sizes use brotli and include the code.")
    for t in (9, 10, 11, 12, 13, 14, 15, 16, 17):
        out.append(f'<path d="M{X(t):.1f} 90 V330" stroke="#e3e8eb"/>')
        text(X(t), 352, f"{t} MB", "middle")
    for t in (1.20, 1.22, 1.24, 1.26, 1.28, 1.30, 1.32, 1.34, 1.36):
        out.append(f'<path d="M90 {Y(t):.1f} H850" stroke="#e3e8eb"/>')
        text(82, Y(t) + 5, f"{t:.2f}", "end")
    out.append(f'<path d="M{X(cap / 1e6):.1f} 84 V330" stroke="#b84012" stroke-width="2" stroke-dasharray="6 4"/>')
    text(X(cap / 1e6) - 6, 80, "16 MB cap", "end", color="#b84012")
    ctrl = report["trainer_roundtrip_bpb"]
    out.append(f'<path d="M90 {Y(ctrl):.1f} H850" stroke="#3b4c5d" stroke-dasharray="3 3"/>')
    text(96, Y(ctrl) - 6, f"official int8 control {ctrl:.4f}", color="#3b4c5d")
    for a, x, y in zip(arms, xs, ys):
        color = "#146477" if a["keep_embedding"] else "#8a96a0"
        out.append(f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="7" fill="{color}" stroke="white"/>')
        tag = f'{a["bits"]}-bit' + (" + 16-bit embedding" if a["keep_embedding"] else "")
        shown = f"{y:.4f}" if y <= y1 else f"{y:.3f} (off chart)"
        right = x > 14  # labels near the cap go on the left so they stay inside the chart
        text(X(x) + (-11 if right else 11), Y(y) + (16 if a["keep_embedding"] and right else 5),
             f"{tag}: {shown}", "end" if right else "start", size=13)
    text(24, 392, "Teal: token embedding kept in 16 bits. Grey: everything quantized. 5-bit grey (1.655) is above the chart.")
    return "\n".join(out + ["</g>", "</svg>", ""])


def main():
    report = json.loads((ROOT / "results/compress_official.json").read_text())
    path = ROOT / "docs/figures/compress_official.svg"
    path.write_text(draw(report))
    print(path)


if __name__ == "__main__":
    main()
