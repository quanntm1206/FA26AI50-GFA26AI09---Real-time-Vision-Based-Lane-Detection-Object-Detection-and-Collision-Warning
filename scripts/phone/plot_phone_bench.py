"""Chart of the E5 phone bench (phone_bench_v1.json): total_ms p50 per config, mean of the latency rounds, with min-max bars.
  python scripts/phone/plot_phone_bench.py docs/reports/e5/phone_bench_v1.json docs/reports/e5/phone_bench_v1_latency.png"""
import json
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = {"yolo11n_gpu": "yolo11n 544x960\nLiteRT GPU", "yolo11n_cpu": "yolo11n 544x960\nLiteRT CPU", "yolov8s_int8_320": "yolov8s int8 320\n(deployed)",
          "clrnet640": "CLRNet 640x256\n(E5)", "clrnet800_fp32": "CLRNet 800x320\nfp32 (deployed)", "clrnet800_int8": "CLRNet 800x320\nint8",
          # amendment 58 level 3 (summarize_level3_bench.py)
          "op_qdq_htp": "openpilot supercombo\nQDQ u16, QNN HTP", "op_fp32_cpu": "openpilot supercombo\nfp32, ORT CPU", "app_lane_htp": "app lane UFLDv2\nQDQ, QNN HTP",
          "app_det": "app detector D-d\nyolo11n 544x960 GPU"}


def main(src, dst):
    d = json.load(open(src))
    g = defaultdict(list)
    for k, v in d["latency"].items():
        if "_lat_" in k:
            g[k.split("_", 3)[3]].append(v["total_ms"]["p50"])
    keys = [k for k in LABELS if k in g]
    mean = [sum(g[k]) / len(g[k]) for k in keys]
    lo = [m - min(g[k]) for m, k in zip(mean, keys)]
    hi = [max(g[k]) - m for m, k in zip(mean, keys)]
    colors = ["#1f77b4" if "yolo" in k else "#2ca02c" for k in keys]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.bar(range(len(keys)), mean, yerr=[lo, hi], color=colors, capsize=4)
    for i, m in enumerate(mean):
        ax.text(i, m + 8, f"{m:.0f} ms", ha="center", fontsize=9)
    ax.set_xticks(range(len(keys)), [LABELS[k] for k in keys], fontsize=8)
    ax.set_ylabel(d.get("ylabel", "total ms p50 (pre + infer + post)"))
    ax.set_title(d.get("title", "Samsung A73, 300 images, 3 rounds (bars: min-max over rounds)"))
    fig.tight_layout()
    fig.savefig(dst, dpi=150)


if __name__ == "__main__":
    main(*sys.argv[1:3])
