"""Pareto chart of phone_fps_v1.json: bench FPS on the Samsung A73 (1000 / total_ms p50) against BDD val mAP50 (7 classes) for
every E5 variant x backend, G1 line, deployed model as a vertical reference.
  python scripts/phone/plot_phone_fps.py docs/reports/e5/phone_fps_v1.json docs/reports/e5/phone_fps_v1_pareto.png"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main(src, dst):
    d = json.load(open(src))
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for r in d["pareto"]:
        if r["mAP50_7_10k"] is None:
            continue
        gpu = r["config"].endswith("_gpu")
        int8 = "_int8_" in r["config"]
        bad = r["config"] == "544x960_int8_gpu"          # fails phone parity
        ax.scatter(r["fps_bench"], r["mAP50_7_10k"], marker="o" if gpu else "s", s=60,
                   facecolors="none" if bad else ("#d62728" if int8 else "#1f77b4"), edgecolors="#d62728" if int8 else "#1f77b4")
        ax.annotate(r["config"].replace("_", " "), (r["fps_bench"], r["mAP50_7_10k"]), fontsize=7, xytext=(4, 3), textcoords="offset points")
    dep = next(r for r in d["pareto"] if r["config"] == "deployed_yolov8s_int8_320")
    ax.axvline(dep["fps_bench"], color="gray", ls=":", lw=1)
    ax.text(dep["fps_bench"] + 0.3, 0.44, "deployed yolov8s int8 320", fontsize=7, color="gray", rotation=90)
    ax.axhline(0.5673, color="green", ls="--", lw=1)
    ax.text(0.5, 0.5690, "G1 0.5673", fontsize=8, color="green")
    ax.set_xlabel("bench FPS on A73 (1000 / total ms p50, 300 BDD val images)")
    ax.set_ylabel("BDD val mAP50, 7 classes (int8: 2k-image estimate)")
    ax.set_title("E5 yolo11n variants: blue fp16, red int8; circle GPU, square CPU; hollow = fails phone parity")
    fig.tight_layout()
    fig.savefig(dst, dpi=150)


if __name__ == "__main__":
    main(*sys.argv[1:3])
