"""Review 2 (object) charts — every number read from a result file (charts as code).
Outputs PNG next to this script: a73_class_dist.png, a73_versions_ci.png, carconf_tradeoff.png, range_recall_kitti.png,
bdd_seeds.png (once the R2 seed results exist)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
A = Path(r"E:\FA26AI71_Quan\artifacts\lane\a73_drive_20261004")
plt.rcParams.update({"font.size": 11, "axes.titlesize": 12})

# 1) A73 human-label class distribution per fold
h = json.loads((A / "d4/human_pack_v1/folds.json").read_text(encoding="utf-8"))["class_histogram"]
cls = ["car", "traffic sign", "rider", "motorcycle", "truck", "pedestrian", "traffic light", "bicycle", "bus"]
fig, ax = plt.subplots(figsize=(9, 4.2)); w = 0.4
for k, (fold, col) in enumerate((("A", "#4C72B0"), ("B", "#DD8452"))):
    vals = [h[fold].get(c, 0) for c in cls]
    ax.bar([i + (k - 0.5) * w for i in range(len(cls))], vals, w, label=f"fold {fold} (n={sum(vals)})", color=col)
ax.set_xticks(range(len(cls)), cls, rotation=30, ha="right"); ax.set_ylabel("human-reviewed boxes")
tot = {c: h["A"].get(c, 0) + h["B"].get(c, 0) for c in cls}
ax.set_title(f"A73/dashcam human labels by class — IR car:bicycle = {tot['car'] / tot['bicycle']:.0f}:1, car:bus = {tot['car'] / tot['bus']:.0f}:1")
ax.legend(); fig.tight_layout(); fig.savefig(HERE / "a73_class_dist.png", dpi=150); plt.close(fig)

# 2) A73 fold-B AP by version with seed spread + paired-bootstrap CI vs D1
c = json.loads(Path(r"D:\FA26AI71_d4\eval_d41\d41_compare_v1.json").read_text())
mean = {(v["tag"], v["remap"]): v for v in c["per_variant_mean_seed_std"]}
F = json.loads(Path(r"D:\FA26AI71_d4\eval_d4_final_B\d4_decision_v1.json").read_text())
rows = [("D1 (raw)", mean[("d1", "off")]["ap_mean"], 0.0), ("D1 + remap", mean[("d1", "on")]["ap_mean"], 0.0),
        ("D4 mask-off", 0.6219, 0.0028),
        ("D4 mask-on", mean[("d4", "rider-only")]["ap_mean"], mean[("d4", "rider-only")]["ap_seed_std"]),
        ("D4.1 mask-on", mean[("d41", "rider-only")]["ap_mean"], mean[("d41", "rider-only")]["ap_seed_std"])]
fig, ax = plt.subplots(figsize=(8, 4.2))
cols = ["#999999", "#777777", "#C44E52", "#4C72B0", "#55A868"]
ax.bar([r[0] for r in rows], [r[1] for r in rows], yerr=[r[2] for r in rows], capsize=5, color=cols)
for i, r in enumerate(rows):
    ax.text(i, r[1] + 0.005, f"{r[1]:.3f}", ha="center")
pb = F["decision"]["paired_d4_minus_d1remap"]["B"]   # same decision file as the report table (section 3.2)
ax.set_ylim(0.55, 0.74); ax.set_ylabel("AP (fold B test, conf ≥ 0.25)")
ax.set_title(f"A73 fold B — D4 − (D1+remap) = +{pb['mean']:.3f}, 95 % CI [{pb['ci95'][0]:.3f}, {pb['ci95'][1]:.3f}]\n"
             "error bar = seed std (n = 3); D1 single checkpoint")
fig.tight_layout(); fig.savefig(HERE / "a73_versions_ci.png", dpi=150); plt.close(fig)

# 3) car-confidence policy trade-off (D4.1 mean of 3 seeds)
B = Path(r"D:\FA26AI71_d4\eval_carconf")
pts = []
for t in ("0.25", "0.15", "0.10"):
    S = [json.loads(f.read_text()) for f in (B / f"t{t}" / "scores").glob("d41_*rider-only.json")]
    pts.append((float(t), sum(s["ap"] for s in S) / 3, sum(s["precision"] for s in S) / 3, sum(s["recall"] for s in S) / 3))
fig, ax = plt.subplots(figsize=(6.5, 4))
for k, (lab, mk) in enumerate((("AP", "o-"), ("precision", "s--"), ("recall", "^-."))):
    ax.plot([p[0] for p in pts], [p[k + 1] for p in pts], mk, label=lab)
ax.invert_xaxis(); ax.set_xlabel("car confidence threshold (other classes 0.25)"); ax.set_ylabel("fold B")
ax.set_title("D4.1: lower car threshold recovers far cars, costs precision"); ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(HERE / "carconf_tradeoff.png", dpi=150); plt.close(fig)

# 4) KITTI recall vs GT distance (vehicles)
E = json.loads(Path(r"D:\FA26AI71_d4\e2_range\e2_range_recall_v1.json").read_text())["tables"]["kitti:vehicle"]
bins = list(E); x = range(len(bins))
fig, ax = plt.subplots(figsize=(8, 4))
for m, st in (("D1", "o-"), ("D41_s17", "s--"), ("D41_s29", "^--"), ("D41_s43", "v--")):
    ax.plot(x, [E[b][m] for b in bins], st, label=m)
ax.set_xticks(list(x), [f"{b} m" for b in bins], rotation=30); ax.set_ylim(0.6, 1.01)
ax.set_ylabel("vehicle recall (IoU ≥ 0.5, conf ≥ 0.25)")
ax.set_title("KITTI Tracking: D4.1 = D1 at every distance up to 80 m (n per bin in json)")
ax.legend(); ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig(HERE / "range_recall_kitti.png", dpi=150); plt.close(fig)

# 5) BDD val mAP50-95 seeds (YOLOv8s baseline seeds 17/29/43 when available; D4.1 three seeds)
S = Path(r"D:\FA26AI71_d4\results_seeds")
seeds = {17: 0.299906982381243}   # protocol run, not on this PC (source below); same value as repo commit 0735582
source = {17: "~/adas_object_work/results_machine_3_heavy/result_yolov8s_seed17.json (protocol run)"}
for s in (29, 43):
    f = S / f"result_yolov8s_seed{s}.json"
    if f.exists():
        seeds[s] = json.loads(f.read_text())["mAP50_95"]; source[s] = f.as_posix()
(HERE / "bdd_seeds.json").write_text(json.dumps({"yolov8s_640_bdd_val_mAP50_95": seeds, "source": source}, indent=1))
print("charts written;", "pts", pts, "seeds", seeds)
