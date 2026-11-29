"""Figure: waterfall of false warnings per minute, PC teacher to phone default (v28). Data: data_gap.csv"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import style  # noqa: E402

C = style.COLOR
rows = list(csv.DictReader(open(Path(__file__).parent / "data_gap.csv", encoding="utf-8")))
v = [float(r["false_per_min"]) for r in rows]
fig, ax = style.figure(height_cm=7)
labels = ["PC D1 teacher\n(start)", "Detector\nD1 to D-d", "PNG to\nH.264 clip", "PyTorch to\nphone TFLite\nfp16", "ByteTrack to\nSimpleTracker",
          "Geo lead to\napp lead", "Phone default\n(end)"]
ax.bar(0, v[0], 0.6, color=C["OURS_PC"])
ax.text(0, v[0] + 0.03, f"{v[0]:.3f}", ha="center", fontsize=7.5)
for i in range(1, 6):
    d = v[i] - v[i - 1]
    ax.bar(i, d, 0.6, bottom=v[i - 1], color=C["LYNE_A"] if d > 0.001 else C["NEUTRAL"])
    if d >= 0.2:
        ax.text(i, v[i - 1] + d / 2, f"+{d:.2f}", ha="center", va="center", fontsize=7.5, color=C["TEXT"])
    else:
        ax.text(i, v[i] + 0.03, f"+{d:.2f}" if d > 0.001 else "0", ha="center", fontsize=7.5)
    ax.plot([i - 0.7, i - 0.3], [v[i - 1]] * 2, color=C["NEUTRAL"], lw=0.6)
ax.plot([5.3, 5.7], [v[5]] * 2, color=C["NEUTRAL"], lw=0.6)
ax.bar(6, v[5], 0.6, color=C["OURS"])
ax.text(6, v[5] + 0.03, f"{v[5]:.3f}", ha="center", fontsize=7.5)
ax.axhline(1.0, color=C["PASS"], ls="--", lw=1)
ax.text(5.0, 0.93, "target 1.0 per min", color=C["PASS"], fontsize=7.5, va="top", ha="center")
ax.set_xticks(range(7))
ax.set_xticklabels(labels, fontsize=7)
ax.set_ylim(0, 1.85)
ax.set_ylabel("False warnings per minute")
ax.grid(axis="x", visible=False)
style.save(fig, "fig_gap")
