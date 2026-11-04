"""New charts for the full object report, drawn from docs/reports/object/object_numbers.json only (charts as code):
  fig_task2_detectors.png  Task 2 BDD val mAP50-95 (10 classes, 640) of the three detector families + YOLOv10n baseline
  fig_a73_foldB_ap7.png    AP7 on A73 fold B (GT4w2, 299 held-out frames): D1, R1, nano D-b, nano D-d
  fig_fcw_a73_onsets.png   A73 FCW onsets per 10 min, runtime detector (pkg10) vs R1, without / with the 34.2 px lead-height gate
  python scripts/report/plot_object_report.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
D = REPO / "docs" / "reports" / "object"
V = {n["id"]: n["value"] for n in json.loads((D / "object_numbers.json").read_text(encoding="utf-8"))}
OUT = D / "figures"


def bars(fname, labels, values, ylabel, title, fmt="{:.3f}", colors=None, ylim=None):
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.bar(range(len(values)), values, color=colors or "#1f77b4")
    for i, v in enumerate(values):
        ax.text(i, v, fmt.format(v), ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(len(values)), labels, fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    if ylim:
        ax.set_ylim(*ylim)
    fig.tight_layout()
    fig.savefig(OUT / fname, dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    bars("fig_task2_detectors.png", ["YOLOv8s", "YOLOv10s", "YOLO11s", "YOLOv10n\n(baseline 1)"],
         [V["t2_v8s_map5095"], V["t2_v10s_map5095"], V["t2_y11s_map5095"], V["t2_v10n_map5095"]],
         "BDD val mAP50-95", "Task 2: BDD100K val, 10 classes, imgsz 640, seed 17", fmt="{:.4f}", ylim=(0.2, 0.32),
         colors=["#1f77b4", "#7f7f7f", "#7f7f7f", "#c7c7c7"])
    bars("fig_a73_foldB_ap7.png", ["D1 YOLOv8s\n(BDD)", "R1 YOLOv8s 1280\n(BDD + A73 fold A)", "D-b yolo11n\n(BDD)", "D-d yolo11n\n(BDD + A73 fold A)"],
         [V["w2_ap7_d1_B"], V["w2_ap7_r1_B"], V["e5_db_foldB_ap7"], V["e5_dd_foldB_ap7"]],
         "AP7 (conf >= 0.25, IoU 0.5)", "A73 fold B, 299 held-out frames, truth GT4w2 (D1/R1: mean of 3 seeds; nano: 1 seed)",
         colors=["#7f7f7f", "#1f77b4", "#c7c7c7", "#2ca02c"], ylim=(0.3, 0.52))
    fig, ax = plt.subplots(figsize=(6.5, 4))
    x = [0, 1]
    ax.bar([i - 0.18 for i in x], [V["fcw_a73_pkg10_per10"], V["fcw_a73_r1_per10"]], 0.36, label="no gate", color="#7f7f7f")
    ax.bar([i + 0.18 for i in x], [V["fcw_a73_pkg10_gated"], V["fcw_a73_r1_gated"]], 0.36, label="34.2 px lead-height gate", color="#1f77b4")
    for i, (a, b) in enumerate([(V["fcw_a73_pkg10_per10"], V["fcw_a73_pkg10_gated"]), (V["fcw_a73_r1_per10"], V["fcw_a73_r1_gated"])]):
        ax.text(i - 0.18, a, f"{a:.1f}", ha="center", va="bottom", fontsize=9)
        ax.text(i + 0.18, b, f"{b:.1f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, ["runtime detector pkg10\n(YOLOv8s 960)", "R1 (YOLOv8s 1280)"])
    ax.set_ylabel("FCW onsets per 10 min (all, unlabelled)")
    ax.set_title("A73, 6 clips (~59 min), same runtime code and flags", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_fcw_a73_onsets.png", dpi=150)
    print("charts written to", OUT)


if __name__ == "__main__":
    main()
