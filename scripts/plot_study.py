"""Generate panels from the checked-in run table."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

rows = json.loads(Path("results/study.json").read_text())
golf = "adaptive" in rows[0]
fig, axes = plt.subplots(1,2,figsize=(10,4.7),layout="constrained")
colors = ["#005E73","#B44316","#525683"]
for ax, width in zip(axes, (128,256)):
    panel = [r for r in rows if r["config"]["width"]==width]
    if not panel:
        ax.remove()
        fig.set_size_inches(6.6,4.7)
        continue
    steps = sorted(set(r["config"]["steps"] for r in panel))
    for j, shared in enumerate((False,True)):
        vals = []
        for step in steps:
            sample = sorted((r for r in panel if r["config"]["steps"]==step and r["config"]["shared"]==shared),
                            key=lambda r:r["config"]["seed"])
            assert [r["config"]["seed"] for r in sample]==list(range(5))
            vals.append([r["adaptive"]["test_bpb"]-r["uniform5"]["test_bpb"] if golf else r["test_bpb"] for r in sample])
        y = np.array(vals)
        x = np.arange(len(steps)) + (j-.5)*.1
        ax.errorbar(x,y.mean(1),yerr=2.776*y.std(1,ddof=1)/np.sqrt(5),label=["Independent","Shared"][j],
                    color=colors[j], marker="o",capsize=4,lw=2)
        ax.scatter(np.repeat(x,5),y.ravel(),s=10,c=colors[j],alpha=.5)
    if golf:
        ax.axhline(0,color="#35394A",lw=.8)
    ax.set_xticks(range(len(steps)),[str(i) for i in steps])
    ax.set_title(f"Width {width}",loc="left",weight="bold")
    ax.set_xlabel("Optimizer steps")
    ax.set_ylabel("Adaptive minus uniform 5-bit (bits/byte)" if golf else "Test bits per byte")
    ax.grid(axis="y",alpha=.2)
    ax.spines[["right","top"]].set_visible(False)
axes[0].legend(frameon=False)
fig.suptitle("WikiText-2 byte models   /   Mean and 95% t intervals across five seeds",weight="bold")
Path("docs/figures").mkdir(exist_ok=True)
fig.savefig("docs/figures/study.png",dpi=220)
