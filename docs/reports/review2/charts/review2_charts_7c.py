"""Review 2 (object), 7-class report (post-hoc 7 collision classes): charts as code, numbers read from result files.
  a73_class_dist_7c.png   human-reviewed A73 boxes per class and fold (7 classes)
  a73_versions_ci_7c.png  left: fold B AP7 per version on GT2 (seven_class.json, seed std for 3-seed families);
                          right: D4-7c vs D4 10-class vs Control vs D1 (3 seeds) on GT3c, both folds (d4_7c_decision.json)"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
A = Path(r"E:\FA26AI71_Quan\artifacts\lane\a73_drive_20261004")
SEVEN = ["car", "rider", "motorcycle", "truck", "pedestrian", "bicycle", "bus"]
plt.rcParams.update({"font.size": 11, "axes.titlesize": 12})

h = json.loads((A / "d4/human_pack_v1/folds.json").read_text(encoding="utf-8"))["class_histogram"]
fig, ax = plt.subplots(figsize=(8.5, 4.2)); w = 0.4
for k, (fold, col) in enumerate((("A", "#4C72B0"), ("B", "#DD8452"))):
    vals = [h[fold].get(c, 0) for c in SEVEN]
    ax.bar([i + (k - 0.5) * w for i in range(len(SEVEN))], vals, w, label=f"fold {fold} (n={sum(vals)})", color=col)
tot = {c: h["A"].get(c, 0) + h["B"].get(c, 0) for c in SEVEN}
ax.set_xticks(range(len(SEVEN)), SEVEN, rotation=20, ha="right"); ax.set_ylabel("human-reviewed boxes")
ax.set_title(f"A73/dashcam human labels, 7 collision classes — car:bus = {tot['car'] / tot['bus']:.0f}:1, "
             f"car:bicycle = {tot['car'] / tot['bicycle']:.0f}:1")
ax.legend(); fig.tight_layout(); fig.savefig(HERE / "a73_class_dist_7c.png", dpi=150); plt.close(fig)

S = json.loads((HERE / "seven_class.json").read_text())["a73"]
G = S["B"]["GT2"]
rows = [("D1", G["D1"]), ("D1 + remap", G["D1+remap"]), ("D4 mask-off", G["D4 mask-off"]), ("D4 mask-on", G["D4 mask-on"]),
        ("D4.1", S["B"]["D4.1"]), ("human labels only (R9)", S["B"]["R9 human-only"])]
X = json.loads((HERE / "d4_7c_decision.json").read_text())["folds"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw={"width_ratios": [1.15, 1]})
cols = ["#999999", "#777777", "#C44E52", "#4C72B0", "#55A868", "#8172B2"]
a1.bar([r[0] for r in rows], [r[1]["mean"] for r in rows], yerr=[r[1]["std"] for r in rows], capsize=5, color=cols)
for i, r in enumerate(rows):
    a1.text(i, r[1]["mean"] + 0.006, f"{r[1]['mean']:.3f}", ha="center", fontsize=9)
a1.set_ylim(0.55, 0.74); a1.set_ylabel("AP, 7 classes (fold B test, GT2)")
a1.tick_params(axis="x", rotation=20)
rule = S["B"]["GT2"]["rule_D4on_minus_D1remap_frame"]
a1.set_title(f"Versions on fold B: D4 − (D1+remap) = +{rule['mean']:.3f}, CI95 [{rule['ci95'][0]:.3f}, {rule['ci95'][1]:.3f}]\n"
             "error bar = seed std (3 seeds); D1 single checkpoint", fontsize=10)
fams = [("D1 (3 seeds)", "D1", "#999999"), ("Control", "Control", "#CCB974"), ("D4 10-class", "D4_10c", "#4C72B0"),
        ("D4-7c", "d4_7c", "#55A868")]
w = 0.2
for k, (lab, key, col) in enumerate(fams):
    xs = [i + (k - 1.5) * w for i in range(2)]
    a2.bar(xs, [X[f][key]["mean"] for f in "AB"], w, yerr=[X[f][key]["std"] for f in "AB"], capsize=4, color=col, label=lab)
a2.set_xticks([0, 1], ["test fold A", "test fold B"]); a2.set_ylim(0.55, 0.72); a2.set_ylabel("AP, 7 classes (GT3c)")
p = {f: X[f]["primary_d47c_minus_D1"] for f in "AB"}
a2.set_title("D4-7c (pre-registered): D4-7c − D1\n"
             f"fold A +{p['A']['mean']:.3f} [{p['A']['ci95'][0]:.3f}, {p['A']['ci95'][1]:.3f}] · "
             f"fold B +{p['B']['mean']:.3f} [{p['B']['ci95'][0]:.3f}, {p['B']['ci95'][1]:.3f}]", fontsize=10)
a2.legend(fontsize=8, loc="upper left", ncol=2)
fig.tight_layout(); fig.savefig(HERE / "a73_versions_ci_7c.png", dpi=150); plt.close(fig)
print("written a73_class_dist_7c.png, a73_versions_ci_7c.png;", "car:bus", round(tot["car"] / tot["bus"]), "car:bicycle",
      round(tot["car"] / tot["bicycle"]), "7-class boxes", sum(tot.values()))
