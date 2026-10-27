"""Review 2 (object): loss / metric curves from Ultralytics results.csv (charts as code; data copied to training_curves.json).
Baseline 2 = YOLOv8s COCO -> BDD (seeds 29, 43; seed 17 is a protocol run without results.csv);
D1 = Baseline 2 + 12 epochs RFS @960 (seeds 17, 29, 43);
D4 = D1 s17 + 12 epochs VN mix, trained on fold A (seeds 17, 29, 43). Validation set of every run = BDD100K val."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
D = Path(r"D:\FA26AI71_d4")
RUNS = {
    "Baseline 2 s29": D / "results_seeds/runs/yolov8s_seed29",
    "Baseline 2 s43": D / "results_seeds/runs/yolov8s_seed43",
    # D1 s17 = the parent of every D4 run; its log was copied from WSL ~/adas_object_work/results_finetune into the repo
    "D1 s17": Path(r"E:\wt_d4\docs\reports\review2\repro\run_configs\d1_rfs960\d1_rfs_s17"),
    "D1 s29": D / "runs_d1seeds/d1_rfs_s29",
    "D1 s43": D / "runs_d1seeds/d1_rfs_s43",
    "D4 s17": D / "runs_foldA/d4_foldA_s17_maskon",
    "D4 s29": D / "runs_foldA/d4_foldA_s29_maskon",
    "D4 s43": D / "runs_foldA/d4_foldA_s43_maskon",
}
COLS = ["train/box_loss", "train/cls_loss", "val/box_loss", "val/cls_loss", "metrics/mAP50-95(B)"]
COLOR = {"Baseline 2": "tab:gray", "D1": "tab:blue", "D4": "tab:orange"}

data = {}
for name, run in RUNS.items():
    rows = list(csv.DictReader(open(run / "results.csv", encoding="utf-8")))
    data[name] = {"run": str(run), "epoch": [int(r["epoch"].strip()) for r in rows]}
    for c in COLS:
        data[name][c] = [float(next(v for k, v in r.items() if k.strip() == c)) for r in rows]

fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
panels = [("train/box_loss", "train/cls_loss", "Train loss (box —, cls - -)"),
          ("val/box_loss", "val/cls_loss", "Val loss on BDD val (box —, cls - -)"),
          ("metrics/mAP50-95(B)", None, "BDD val mAP50-95")]
for ax, (a, b, title) in zip(axes, panels):
    for name, d in data.items():
        col = COLOR[name.rsplit(" ", 1)[0]]
        ax.plot(d["epoch"], d[a], color=col, lw=1.4, label=name if b is None else None)
        if b:
            ax.plot(d["epoch"], d[b], color=col, lw=1.2, ls="--")
    ax.set_title(title); ax.set_xlabel("Epoch"); ax.grid(alpha=0.3)
axes[0].set_ylabel("Loss"); axes[2].set_ylabel("mAP50-95")
handles = [Line2D([], [], color=c, label=k) for k, c in COLOR.items()]
axes[0].legend(handles=handles, loc="upper right"); axes[1].legend(handles=handles, loc="upper right")
axes[2].legend(fontsize=7, loc="lower right")
fig.suptitle("Training curves: Baseline 2 (COCO→BDD), D1 (+12 ep RFS @960), D4 (+12 ep VN mix, fold A)")
fig.tight_layout(); fig.savefig(HERE / "training_curves.png", dpi=150); plt.close(fig)
(HERE / "training_curves.json").write_text(json.dumps({"note": __doc__, "runs": data}, indent=1), encoding="utf-8")
for name, d in data.items():
    print(f"{name}: epochs {len(d['epoch'])}, mAP50-95 first {d[COLS[-1]][0]:.4f} last {d[COLS[-1]][-1]:.4f} "
          f"max {max(d[COLS[-1]]):.4f}, val box {d['val/box_loss'][0]:.3f}->{d['val/box_loss'][-1]:.3f}")
