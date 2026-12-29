"""Generate a small paired comparison chart with the standard library."""
from pathlib import Path
import json
import math


def draw(report):
    comparisons = [("uniform5", "Uniform five bits"), ("shuffle", "Shuffled precision")]
    extent = max(abs(x) for entry in report["paired"].values() for x in entry["seed_interval"])
    limit = max(.0005, math.ceil(extent * 2000) / 2000)
    def x(v):
        return 572 + 307*v/limit
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" width="950" height="360" viewBox="0 0 950 360">',
             '<title>Mixed precision minus each matched control in bits per byte</title>',
             '<rect width="100%" height="100%" fill="white"/>',
             '<g font-family="sans-serif" font-size="15" fill="#192635">']
    def label(a,b,caption,anchor="start",size=15):
        lines.append(f'<text x="{a}" y="{b}" font-size="{size}" text-anchor="{anchor}">{caption}</text>')
    label(26,35,"Validation loss at equal stored size",size=24)
    label(26,62,"Mixed minus control in bits per byte. Negative values favor mixed precision.")
    for tick in [-limit,-limit/2,0,limit/2,limit]:
        color = "#3b4c5d" if tick == 0 else "#d7dfe3"
        lines.append(f'<path d="M{x(tick)} 92 V277" stroke="{color}" stroke-width="1.5"/>')
        label(x(tick),301,f"{tick:+.5f}" if tick else "0","middle")
    for pos,(control,title) in enumerate(comparisons):
        y = 131 + 98*pos
        pair = report["paired"][control]
        a,b = pair["seed_interval"]
        label(26,y-3,title,size=18)
        label(26,y+21,f'Mean {pair["mean"]:+.6f}')
        lines.append(f'<path d="M{x(a)} {y} H{x(b)}" stroke="#146477" stroke-width="4"/>')
        mid = x(pair["mean"])
        lines.append(f'<rect x="{mid-6}" y="{y-6}" width="12" height="12" fill="#146477"/>')
        for r in report["rows"]:
            cx,cy = x(r["delta"][control]), y-22+22*r["seed"]
            lines.append(f'<circle cx="{cx}" cy="{cy}" r="5" stroke="white" fill="#b84012"/>')
            label(cx+10,cy+5,str(r["seed"]),size=13)
    label(26,339,"Circles show individual seeds. Squares show paired means. Lines show 95% t intervals across three seeds.")
    return "\n".join(lines+["</g>","</svg>",""])


if __name__ == "__main__":
    data = json.loads(Path("results/mixed.json").read_text())
    Path("docs/figures/mixed.svg").write_text(draw(data))
