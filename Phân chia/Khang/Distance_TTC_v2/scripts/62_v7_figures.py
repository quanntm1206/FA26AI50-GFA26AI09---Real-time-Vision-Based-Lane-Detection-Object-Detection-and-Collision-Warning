"""v7 figures for the thesis, drawn only from the committed results (no recomputation, no Test access).

  /d/adas_work/.venv/Scripts/python.exe scripts/62_v7_figures.py

Writes report/figs_v7/*.png."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.config import PROJECT_DIR, RESULTS_DIR

OUT = PROJECT_DIR / "report" / "figs_v7"
plt.rcParams.update(
    {"font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12, "legend.fontsize": 11}
)
COL = {
    "V2-M": "#4C72B0",
    "GPc": "#DD8452",
    "FUc": "#2CA02C",
    "B2e": "#8172B3",
    "B1": "#937860",
    "V2": "#C44E52",
}


def load(name):
    pins = json.loads((PROJECT_DIR / "protocols" / "inputs.json").read_text())[
        "snapshot"
    ]
    folder = next(k for k in pins if k.endswith(name))
    return RESULTS_DIR / folder


def diagram():
    fig, ax = plt.subplots(figsize=(14, 3.8))
    ax.axis("off")
    W, H = 0.18, 0.30
    boxes = [
        (0.00, 0.55, "Ảnh + box YOLO\n(lớp, y_trên, y_đáy)"),
        (0.25, 0.80, "V2-M\nZ_h = f·H_lớp / h"),
        (0.25, 0.28, "Mặt đường\nZ_g = f·H_cam / (y_đáy − c_y)"),
        (
            0.52,
            0.28,
            "Tự hiệu chỉnh camera\nZ_g' = Z_g · exp(−offset)\noffset = trung vị log(Z_g/Z_h)",
        ),
        (0.80, 0.55, "FUc\nlog Z = Σ w_i log Z_i / Σ w_i\nw_i = 1 / σ_i(Z)²"),
    ]
    for x, y, t in boxes:
        ax.add_patch(
            FancyBboxPatch(
                (x, y - H / 2),
                W,
                H,
                boxstyle="round,pad=0.01",
                fc="#EEF3FA",
                ec="#4C72B0",
            )
        )
        ax.text(x + W / 2, y, t, ha="center", va="center", fontsize=10.5)
    arrows = [
        ((0.18, 0.60), (0.25, 0.78)),
        ((0.18, 0.50), (0.25, 0.32)),
        ((0.43, 0.28), (0.52, 0.28)),
        ((0.43, 0.80), (0.80, 0.62)),
        ((0.70, 0.30), (0.80, 0.50)),
    ]
    for (x0, y0), (x1, y1) in arrows:
        ax.add_patch(
            FancyArrowPatch(
                (x0, y0), (x1, y1), arrowstyle="->", mutation_scale=15, color="#333"
            )
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(
        0.5,
        0.0,
        "Không train mạng. σ_i(Z) và bias fit trên Train D1; offset tính lúc chạy từ các detection, không cần nhãn.",
        ha="center",
        fontsize=10,
    )
    fig.savefig(OUT / "fig_fuc_diagram.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def error_by_distance():
    po = pd.read_csv(load("_test3_analysis") / "test3_per_object.csv")
    edges = [0, 10, 20, 30, 40, 60]
    z = po.z_near.to_numpy()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    centers = [(a + b) / 2 for a, b in zip(edges[:-1], edges[1:])]
    for k in ("V2-M", "GPc", "FUc", "B2e"):
        ab = np.abs(po[f"yolo_{k}"] - z) / z
        vals = [ab[(z >= a) & (z < b)].mean() for a, b in zip(edges[:-1], edges[1:])]
        ax.plot(centers, vals, "o-", color=COL[k], label=k, lw=2)
    ns = [int(((z >= a) & (z < b)).sum()) for a, b in zip(edges[:-1], edges[1:])]
    for c, n in zip(centers, ns):
        ax.text(c, 0.005, f"n={n}", ha="center", fontsize=9, color="#555")
    ax.set_xlabel("Khoảng cách tới mặt gần (m)")
    ax.set_ylabel("AbsRel")
    ax.set_title("Test D3, box YOLO: sai số theo khoảng cách")
    ax.set_ylim(0, None)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.savefig(OUT / "fig_error_by_distance_d3.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def offsets_and_convergence():
    r = json.loads((load("_v7_analysis") / "v7_analysis.json").read_text())
    names = {
        "721.538_172.854": "D1 (f 721,5)",
        "707.049_180.507": "D2 (f 707,0)",
        "718.856_185.216": "D4 (f 718,9)",
    }
    po = pd.read_csv(load("_test3_analysis") / "test3_per_object.csv")
    d3 = float(np.nanmedian(np.log(po["yolo_GP"] / po["yolo_V2-M"])))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.3))
    keys = list(names)
    x = np.arange(len(keys) + 1)
    allc = [r["all_class_offsets"][k] for k in keys] + [d3]
    car = [r["car_only_offsets"][k] for k in keys] + [np.nan]
    a1.bar(x - 0.18, np.exp(allc), 0.36, label="mọi lớp", color="#4C72B0")
    a1.bar(x + 0.18, np.exp(car), 0.36, label="chỉ Car", color="#DD8452")
    a1.axhline(1, color="k", lw=1)
    a1.set_xticks(x, [names[k] for k in keys] + ["D3 (vật được ghép)"], rotation=10)
    a1.set_ylabel("exp(offset) = Z_g / Z_V2-M")
    a1.set_title("Độ lệch mặt đường theo camera (không dùng nhãn)")
    a1.legend()
    for k, lab in names.items():
        c = r["offset_convergence_val"].get(k)
        if c:
            n = [int(v) for v in c["by_n"]]
            a2.plot(
                n,
                [100 * (np.exp(c["by_n"][str(v)]["p95_abs_log_error"]) - 1) for v in n],
                "o-",
                label=lab,
            )
    a2.set_xscale("log")
    a2.axvline(200, color="#2CA02C", ls="--", label="pipeline: 200")
    a2.set_xlabel("Số detection dùng để ước lượng offset")
    a2.set_ylabel("Sai số offset p95 (%)")
    a2.set_title("Offset hội tụ theo số detection (Val)")
    a2.legend()
    a2.grid(alpha=0.3)
    fig.savefig(OUT / "fig_camera_offsets.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def jitter():
    r = json.loads((load("_v7_analysis") / "v7_analysis.json").read_text())[
        "mechanism_val"
    ]["gt_box_jitter"]
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, which in zip(axs, ("top", "bottom", "both")):
        px = [0, 1, 2, 4]
        for k in ("V2-M", "FUc"):
            base = json.loads((load("_v7_analysis") / "v7_analysis.json").read_text())[
                "val"
            ]["gt"][k]["all"]["abs_rel"]["est"]
            ax.plot(
                px,
                [base] + [r[f"{which}_{p}px"][k] for p in px[1:]],
                "o-",
                color=COL[k],
                label=k,
                lw=2,
            )
        ax.set_title(
            {
                "top": "nhiễu cạnh trên",
                "bottom": "nhiễu cạnh đáy",
                "both": "nhiễu cả hai cạnh",
            }[which]
        )
        ax.set_xlabel("σ nhiễu (px)")
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("AbsRel (Val, box GT + nhiễu)")
    axs[0].legend()
    fig.savefig(OUT / "fig_box_jitter.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def ttc():
    r = json.loads((load("_ttc_standard") / "ttc_standard.json").read_text())
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
    b = r["ttc_error_by_gt_bin"]
    ks = list(b)
    a1.bar(
        ks, [b[k]["median_abs"] for k in ks], color="#4C72B0", label="trung vị |sai số|"
    )
    a1.plot(
        ks, [b[k]["p90_abs"] for k in ks], "o-", color="#C44E52", label="p90 |sai số|"
    )
    for i, k in enumerate(ks):
        a1.text(i, b[k]["median_abs"] + 0.05, f"n={b[k]['n']}", ha="center", fontsize=9)
    a1.set_xlabel("TTC GT (s)")
    a1.set_ylabel("Sai số TTC (s)")
    a1.set_title("Sai số TTC theo bin TTC GT (D1, 16 chuỗi)")
    a1.legend()
    s = r["threshold_sweep_vs_gt_warn"]["by_pred_threshold"]
    th = sorted(s, key=float)
    a2.plot(
        [s[t]["recall"] for t in th],
        [s[t]["precision"] for t in th],
        "o-",
        color="#2CA02C",
    )
    for t in th:
        a2.annotate(
            t,
            (s[t]["recall"], s[t]["precision"]),
            textcoords="offset points",
            xytext=(4, 4),
            fontsize=9,
        )
    a2.set_xlabel("Recall (object-frame)")
    a2.set_ylabel("Precision")
    a2.set_title("Quét ngưỡng dự đoán, GT: TTC ≤ 2,7 s")
    a2.grid(alpha=0.3)
    fig.savefig(OUT / "fig_ttc_standard.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (diagram, error_by_distance, offsets_and_convergence, jitter, ttc):
        f()
        print("ok", f.__name__)


if __name__ == "__main__":
    main()
