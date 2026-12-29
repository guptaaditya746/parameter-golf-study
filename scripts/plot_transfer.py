"""Chart of the FineWeb transfer: stored size against score for each precision and seed."""
import json
from pathlib import Path

import numpy as np

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TEAL, ORANGE, GRAY, INK, MUTED = "#005E73", "#B44316", "#8A8FA3", "#1F2230", "#6B6F80"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#C9CCD6", "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "axes.titlesize": 12})

runs = json.loads(Path("results/transfer.json").read_text())
arms = [("fp32", "full precision (32-bit)", GRAY), ("uniform4", "4-bit everywhere", ORANGE),
        ("uniform5", "5-bit everywhere", TEAL), ("adaptive", "adaptive bits per matrix", INK)]
fig, (ax, zoom) = plt.subplots(1, 2, figsize=(9.6, 4.2), layout="constrained", width_ratios=[1.5, 1])
for name, label, colour in arms:
    mb = np.array([r["arms"][name]["payload"] for r in runs]) / 1e6
    bpb = np.array([r["arms"][name]["bpb"] for r in runs])
    marker = "x" if name == "adaptive" else "o"
    ax.scatter(mb, bpb, s=55, color=colour, marker=marker, zorder=3, label=label)
    if name == "adaptive":
        base = [(r["arms"]["uniform5"]["payload"] / 1e6, r["arms"]["uniform5"]["bpb"]) for r in runs]
        for (bx, by), x, y in zip(base, mb, bpb):
            zoom.plot([bx, x], [by, y], color="#C9CCD6", lw=1, zorder=1)
    if name in ("uniform5", "adaptive"):
        zoom.scatter(mb, bpb, s=70, color=colour, marker=marker, zorder=3)
        for seed, x, y in zip((r["config"]["seed"] for r in runs), mb, bpb):
            if name == "adaptive":
                zoom.annotate(f"seed {seed}", (x, y), xytext=(6, -3), textcoords="offset points", fontsize=8,
                              color=MUTED)
ax.set_xscale("log")
ax.set_xticks([6, 8, 10, 20, 40], ["6", "8", "10", "20", "40"])
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel("stored weights (MB, log scale)")
ax.set_ylabel("validation bits per byte (lower is better)")
ax.grid(color="#ECEDF1")
ax.legend(frameon=False, loc="upper right")
ax.set_title("Adaptive bits land on top of plain 5-bit")
zoom.set_title("Zoom on the 5-bit corner (lines join the same seed)", fontsize=10)
zoom.set_xlabel("stored weights (MB)")
zoom.grid(color="#ECEDF1")
fig.text(0.01, -0.05, "FineWeb, 11.6M-parameter model, 3 seeds, scored after decoding the stored weights. "
         "Adaptive used up to 1% fewer bytes and scored the same as 5-bit within 0.0002 bits per byte.",
         fontsize=8, color=MUTED)
Path("docs/figures").mkdir(parents=True, exist_ok=True)
fig.savefig("docs/figures/transfer.png", dpi=200, bbox_inches="tight")
