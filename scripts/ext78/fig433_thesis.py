"""Figure 4.3.3 for the thesis: operating curve over the level-1 TTC threshold (amendment 79), print-clean labels."""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

c = json.load(open("E:/week_runs/a79/curve.json", encoding="utf-8"))["curve"]
x = [r["threats"] for r in c]
hi = [r["false_per_h_pess"] for r in c]
lo = [r["false_per_h_opt"] for r in c]
w = [r["warn_s"] for r in c]

INK, MUTED, GRID = "#1f2933", "#52606d", "#d9dee3"
BLUE, BAND = "#1f5fa8", "#c6dbef"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED})
fig, ax = plt.subplots(figsize=(7, 4.5), dpi=300)
ax.fill_between(x, lo, hi, color=BAND, linewidth=0, label="Range when unlabelled onsets count as neutral")
ax.plot(x, hi, color=BLUE, linewidth=2, marker="o", markersize=6, markeredgecolor="white", markeredgewidth=1.2,
        label="Unlabelled onsets counted as false", zorder=3)
for xi, yi, wi in zip(x, hi, w):
    shipped = abs(wi - 2.7) < 1e-9
    txt = f"{wi:.1f} s (shipped)" if shipped else f"{wi:.1f} s"
    ax.annotate(txt, (xi, yi), textcoords="offset points", xytext=(-8, 7), fontsize=9, color=INK,
                fontweight="bold" if shipped else "normal", ha="right", va="bottom")
ax.plot([x[w.index(2.7)]], [hi[w.index(2.7)]], marker="o", markersize=9, color=BLUE, markeredgecolor="white",
        markeredgewidth=1.5, zorder=4)
ax.set_xlabel("Valid threats caught (11 A73 test segments, 2.98 h)")
ax.set_ylabel("False level-1 warnings per hour")
ax.set_xlim(30, 110)
ax.set_ylim(10, 35)
ax.grid(True, color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(loc="upper left", frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(sys.argv[1])
print("saved", sys.argv[1])
