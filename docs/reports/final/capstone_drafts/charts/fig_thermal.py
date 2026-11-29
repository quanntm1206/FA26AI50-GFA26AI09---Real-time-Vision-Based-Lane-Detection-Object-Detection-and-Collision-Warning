"""Figure: frame rate cool vs hot phone and time share by Android thermal status. Data: data_thermal.csv"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np  # noqa: E402
import style  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

C = style.COLOR
rows = list(csv.DictReader(open(Path(__file__).parent / "data_thermal.csv", encoding="utf-8")))
A = [r for r in rows if r["panel"] == "a"]
fig, (ax, bx) = style.figure(height_cm=7, ncols=2, gridspec_kw={"width_ratios": [1.25, 1]})
col = {"cool": C["OURS"], "cool with fan": C["OURS_PC"], "hot (default app_v9)": C["LYNE_A"]}
lab = {"cool": "Cool phone, no fan", "cool with fan": "Cool, fan (mean of 6 runs)", "hot (default app_v9)": "Hot phone, MODERATE"}
x = np.arange(len(A))
ax.bar(x, [float(r["fps_mean_hz"]) for r in A], 0.65, color=[col[r["condition"]] for r in A])
for i, r in enumerate(A):
    ax.text(i, float(r["fps_mean_hz"]) + 0.2, f'{float(r["fps_mean_hz"]):.2f}', ha="center", fontsize=7)
ax.axhline(10, color=C["PASS"], ls="--", lw=1)
ax.text(3, 10.25, "10 Hz gate", color=C["PASS"], ha="center", fontsize=7.5)
ax.set_xticks(x)
ax.set_xticklabels([r["label"].replace(" (", "\n(") for r in A], fontsize=7)
ax.set_ylim(0, 15.5)
ax.set_ylabel("Mean frame rate (Hz)")
ax.set_title("(a) Frame rate by condition", loc="left")
ax.grid(axis="x", visible=False)
ax.legend(handles=[Patch(color=col[k], label=lab[k]) for k in col], loc="upper center",
          bbox_to_anchor=(0.5, -0.2), ncol=1, frameon=False, fontsize=7)

hot = [r for r in rows if r["share_none"]]
st = [("share_none", "NONE", C["PASS"]), ("share_light", "LIGHT", C["FP"]),
      ("share_moderate", "MODERATE", C["LYNE_A"]), ("share_severe", "SEVERE", C["FAIL"])]
y = np.arange(len(hot))[::-1]
left = np.zeros(len(hot))
for k, n, c in st:
    v = np.array([float(r[k]) * 100 for r in hot])
    bx.barh(y, v, 0.6, left=left, color=c, label=n)
    for yi, l, vi in zip(y, left, v):
        if vi >= 9:
            bx.text(l + vi / 2, yi, f"{vi:.0f}", ha="center", va="center", fontsize=7,
                    color=C["TEXT"] if n == "LIGHT" else "white")
    left += v
bx.set_yticks(y)
bx.set_yticklabels([r["label"].replace("G3 ", "") + f'\n{float(r["fps_mean_hz"]):.2f} Hz' for r in hot], fontsize=7)
bx.set_xlim(0, 100)
bx.set_xlabel("Share of 20-min run (%)")
bx.set_title("(b) Time per thermal status", loc="left")
bx.grid(axis="y", visible=False)
bx.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False, fontsize=7)
style.save(fig, "fig_thermal")
