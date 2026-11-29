"""Figure: frame rate along the optimisation ladder F0-F13 with gates T10 / T15. Data: data_fps_ladder.csv"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np  # noqa: E402
import style  # noqa: E402

C = style.COLOR
rows = list(csv.DictReader(open(Path(__file__).parent / "data_fps_ladder.csv", encoding="utf-8")))
fig, ax = style.figure(height_cm=8)
x = np.arange(len(rows))
w = 0.38
a = [float(r["fps_0_5min"]) for r in rows]
b = [float(r["warn_rate_5_20min"]) for r in rows]
ship = [r["shipped"] == "1" for r in rows]
ax.bar(x - w / 2, a, w, color=C["OURS_PC"], label="Minutes 0-5, mean fps (gate T15)")
ax.bar(x + w / 2, b, w, color=C["OURS"], label="Minutes 5-20, warn_rate (gate T10)")
for i, s in enumerate(ship):
    if s:
        ax.bar(i - w / 2, a[i], w, fill=False, edgecolor=C["LYNE_A"], linewidth=1.6)
        ax.bar(i + w / 2, b[i], w, fill=False, edgecolor=C["LYNE_A"], linewidth=1.6)
for i in x:
    ax.text(i - w / 2, a[i] + 0.2, f"{a[i]:.1f}", ha="center", fontsize=7)
    ax.text(i + w / 2, b[i] + 0.2, f"{b[i]:.1f}", ha="center", fontsize=7)
ax.axhline(10, color=C["PASS"], ls="--", lw=1)
ax.text(-0.45, 10.2, "T10 = 10", color=C["PASS"], fontsize=7.5, va="bottom")
ax.axhline(15, color=C["FAIL"], ls="--", lw=1)
ax.text(-0.45, 15.2, "T15 = 15", color=C["FAIL"], fontsize=7.5, va="bottom")
ax.set_xticks(x)
ax.set_xticklabels([r["variant"] + ("\n(shipped)" if s else "") for r, s in zip(rows, ship)])
ax.set_ylim(0, 17.5)
ax.set_xlabel("Variant (each builds on the previous; F0 = CLRNet on CPU)")
ax.set_ylabel("Frame rate (fps)")
ax.grid(axis="x", visible=False)
ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.86), frameon=False)
style.save(fig, "fig_fps_ladder")
