"""v4 figures and Markdown tables, read only from the JSON of the finished v4 runs (no recomputation, no Test data).

  python scripts/17_v4_figures.py [--audit-accuracy DIR ...]

Writes outputs/<stamp>_v4_figures/: fig_error_budget.png, fig_lodo.png, fig_val_ablation.png, fig_ttc_reference.png,
fig_carla_cameras.png and tables_v4.md (T1..T13, each with its source JSON and status PRIMARY / SECONDARY / EXPLORATORY).
LODO pooled AbsRel per method is not stored in lodo.json: the pooled bar is the n-weighted mean of the fold values (no CI)."""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.config import load_config, out_dir, path_of, write_json

# input run folders (names under outputs/) and the JSON file inside each; overridable on the command line
INPUTS = {
    "repeat": ("20261030T094814Z_audit_repeatability", "audit_repeatability.json"),
    "accuracy": ("20261030T094659Z_audit_accuracy", "audit_accuracy.json"),
    "select": ("20261030T100556Z_select_on_val", "select_on_val.json"),
    "lodo": ("20261030T104002Z_lodo", "lodo.json"),
    "confirm": ("20261030T104037Z_confirm", "confirm.json"),
    "carla": ("20261030T104117Z_carla_exploratory", "carla_exploratory.json"),
}
METHODS4 = ["V2-asis", "V2-M", "G", "CAND"]
ABL = [
    "V2-asis",
    "V2-M",
    "G",
    "S1",
    "S2",
    "S3",
    "P0",
    "P1",
    "YOLOFIT",
    "C",
    "B2",
    "B2e",
]
ABL_LABEL = {"YOLOFIT": "S1-YOLO-fit"}
REFS = ["near", "center"]
FOLDS = ["D1", "D2", "D4"]
DPI = 150
FS = 12
BOX = dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.85)
GREY, BLUE, STRONG = "#9aa5b1", "#1f77b4", "#d62728"
MCOL = {"V2-asis": "#7f7f7f", "V2-M": "#1f77b4", "G": "#2ca02c", "CAND": "#d62728"}

plt.rcParams.update(
    {
        "font.size": FS,
        "axes.titlesize": 14,
        "axes.labelsize": FS + 1,
        "legend.fontsize": FS,
        "xtick.labelsize": FS,
        "ytick.labelsize": FS,
    }
)


def load(args, key):
    folder, name = INPUTS[key]
    base = getattr(args, key) or folder
    p = Path(base)
    if not p.is_absolute():
        p = path_of(args.cfg, "outputs") / p
    f = p / name
    return json.loads(f.read_text(encoding="utf-8")), f"{p.name}/{name}"


def ci_err(d):
    """{'est','lo','hi'} -> (est, [[est-lo],[hi-est]])."""
    return d["est"], [[d["est"] - d["lo"]], [d["hi"] - d["est"]]]


# ------------------------------------------------------------------ figures
def fig_error_budget(acc, run):
    a = acc["a2"]["near"]
    steps = [
        (
            "1. Chiều cao thật\ncủa chính vật thể\n(hộp GT)",
            a["all_objects"]["1 GT box + own dim_h"]["abs_rel"],
        ),
        (
            "2. Chiều cao theo lớp\n(lớp GT, hộp GT)",
            a["all_objects"]["2 GT box + class H (GT class)"]["abs_rel"],
        ),
        (
            "3. Chiều cao theo lớp\ndo detector gán\n(hộp GT)",
            a["all_objects"]["3 GT box + class H (detector class)"]["abs_rel"],
        ),
        (
            "4. Hộp YOLO\n+ lớp detector",
            a["matched_objects"]["4 YOLO box + class H (detector class)"]["abs_rel"],
        ),
    ]
    paired = [
        a["paired_abs_rel_diff"][k]
        for k in ("2-1 (all)", "3-2 (all)", "4-3 (matched, paired)")
    ]
    fig, ax = plt.subplots(figsize=(11, 6.5))
    for i, (lab, d) in enumerate(steps):
        est, err = ci_err(d)
        ax.bar(
            i,
            est,
            0.6,
            yerr=err,
            capsize=5,
            color=STRONG if i == 3 else BLUE,
            ecolor="k",
        )
        ax.text(
            i,
            d["hi"] + 0.003,
            f"{est:.4f}",
            ha="center",
            va="bottom",
            fontsize=FS,
            fontweight="bold",
        )
    for i, p in enumerate(paired):
        y = max(steps[i][1]["est"], steps[i + 1][1]["est"]) + 0.02
        ax.annotate(
            "",
            xy=(i + 1, y),
            xytext=(i, y),
            arrowprops=dict(arrowstyle="->", color="k"),
        )
        ax.text(
            i + 0.5,
            y + 0.002,
            f"Δ = {p['est']:+.4f}\n[{p['lo']:+.4f}; {p['hi']:+.4f}]",
            ha="center",
            va="bottom",
            fontsize=FS,
        )
    ax.set_xticks(range(4), [s[0] for s in steps])
    ax.set_ylim(0, 0.13)
    ax.set_ylabel("AbsRel so với tham chiếu 'near' (tỉ lệ, không thứ nguyên)")
    ax.set_xlabel("Bước ngân sách sai số (khoảng tin cậy 95 %)")
    ax.set_title("A2 - Ngân sách sai số khoảng cách trên Val (tham chiếu near, YOLO)")
    ax.legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, color=BLUE),
            plt.Rectangle((0, 0), 1, 1, color=STRONG),
        ],
        labels=["Hộp GT (mọi vật thể, n=3662)", "Hộp YOLO (khớp GT, n=3002)"],
        loc="upper left",
    )
    fig.text(
        0.01,
        0.005,
        "Δ ghép cặp: bước 2-1, 3-2 trên mọi vật thể; bước 4-3 trên vật thể khớp YOLO.",
        fontsize=FS,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(run / "fig_error_budget.png", dpi=DPI)
    plt.close(fig)


def lodo_pooled(lodo, ref, boxes, m):
    n = [lodo["folds"][f][ref][boxes][m]["n"] for f in FOLDS]
    v = [lodo["folds"][f][ref][boxes][m]["abs_rel"]["est"] for f in FOLDS]
    return float(np.average(v, weights=n))


def fig_lodo(lodo, run):
    groups = FOLDS + ["Gộp (TB theo n)"]
    fig, ax = plt.subplots(figsize=(12.5, 6.8))
    w = 0.2
    best = {g: None for g in range(4)}
    vals = {}
    for k, m in enumerate(METHODS4):
        for g in range(4):
            if g < 3:
                d = lodo["folds"][FOLDS[g]]["near"]["yolo"][m]["abs_rel"]
                vals[m, g] = (d["est"], d["lo"], d["hi"])
            else:
                e = lodo_pooled(lodo, "near", "yolo", m)
                vals[m, g] = (e, None, None)
    for g in range(4):
        best[g] = min(METHODS4, key=lambda m: vals[m, g][0])
    for k, m in enumerate(METHODS4):
        for g in range(4):
            e, lo, hi = vals[m, g]
            x = g + (k - 1.5) * w
            ax.bar(
                x,
                e,
                w,
                color=MCOL[m],
                edgecolor="k" if best[g] == m else "none",
                linewidth=2,
                hatch="//" if m == "V2-asis" else None,
                label=m if g == 0 else None,
            )
            if lo is not None:
                ax.errorbar(x, e, yerr=[[e - lo], [hi - e]], color="k", capsize=3)
            if best[g] == m:
                ax.text(
                    x,
                    (hi if hi else e) + 0.004,
                    f"{e:.4f}",
                    ha="center",
                    va="bottom",
                    fontsize=FS,
                    fontweight="bold",
                    bbox=BOX,
                )
    ax.set_xticks(range(4), groups)
    ax.set_xlabel("Fold leave-one-day-out (ngày bị loại khỏi tập khớp)")
    ax.set_ylabel("AbsRel, near, YOLO (tỉ lệ, không thứ nguyên)")
    ax.set_title("LODO - AbsRel theo fold (near, YOLO); vạch = khoảng tin cậy 95 %")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.25)
    ax.legend(title="Phương pháp (khung đậm = tốt nhất)", loc="upper center", ncol=4)
    pm = lodo["pooled_near_yolo"]
    fig.text(
        0.01,
        0.005,
        "V2-asis không được khớp lại (H cũ theo tâm). Cột gộp: trung bình có trọng số n, không có CI. "
        f"Δ gộp CAND-V2-M = {pm['est']:+.4f} [{pm['lo']:+.4f}; {pm['hi']:+.4f}].",
        fontsize=FS - 0.5 if False else FS,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(run / "fig_lodo.png", dpi=DPI)
    plt.close(fig)


def fig_val_ablation(sel, run):
    y = sel["ablation"]["near"]["yolo"]
    names = [m for m in ABL if m in y]
    est = np.array([y[m]["abs_rel"]["est"] for m in names])
    lo = np.array([y[m]["abs_rel"]["lo"] for m in names])
    hi = np.array([y[m]["abs_rel"]["hi"] for m in names])
    b = int(est.argmin())
    fig, ax = plt.subplots(figsize=(11, 7.5))
    pos = np.arange(len(names))
    ax.barh(
        pos,
        est,
        0.65,
        xerr=[est - lo, hi - est],
        capsize=4,
        color=[STRONG if i == b else GREY for i in range(len(names))],
        ecolor="k",
    )
    for i in range(len(names)):
        ax.text(
            hi[i] + 0.002,
            i,
            f"{est[i]:.4f}",
            va="center",
            fontsize=FS,
            fontweight="bold" if i == b else "normal",
        )
    ax.set_yticks(pos, [ABL_LABEL.get(m, m) for m in names])
    ax.invert_yaxis()
    ax.set_xlim(0, hi.max() * 1.15)
    ax.set_xlabel("AbsRel trên Val (near, hộp YOLO, n = 3002; tỉ lệ, không thứ nguyên)")
    ax.set_ylabel("Biến thể phương pháp")
    ax.set_title("Val - bảng ablation khoảng cách (near, YOLO), CI 95 %")
    ax.legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, color=STRONG),
            plt.Rectangle((0, 0), 1, 1, color=GREY),
        ],
        labels=["Tốt nhất (AbsRel nhỏ nhất)", "Các biến thể còn lại"],
        loc="lower right",
    )
    fig.tight_layout()
    fig.savefig(run / "fig_val_ablation.png", dpi=DPI)
    plt.close(fig)


def fig_ttc_reference(acc, run):
    h = acc["a5"]["hypothesis_scale_change"]
    fig, ax = plt.subplots(figsize=(9.5, 6.3))
    cols = {"center": STRONG, "near": BLUE}
    for k, ref in enumerate(["center", "near"]):
        v = [h[m][f"signed_err_vs_{ref}_s"] for m in ("gt", "yolo")]
        x = np.arange(2) + (k - 0.5) * 0.36
        ax.bar(x, v, 0.36, color=cols[ref], label=f"so với TTC tham chiếu '{ref}'")
        for xi, vi in zip(x, v):
            ax.text(
                xi,
                vi + (0.012 if vi >= 0 else -0.012),
                f"{vi:+.3f}",
                ha="center",
                va="bottom" if vi >= 0 else "top",
                fontsize=FS,
                fontweight="bold",
            )
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(2), ["Hộp GT", "Hộp YOLO"])
    ax.set_xlabel("Nguồn hộp (TTC scale-change, khoảng cách V2-asis)")
    ax.set_ylabel("Sai số TTC có dấu, dự đoán - GT (s)")
    ax.set_title("A5 - Sai số TTC có dấu theo tham chiếu center và near")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - 0.04, hi + 0.04)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(run / "fig_ttc_reference.png", dpi=DPI)
    plt.close(fig)


def carla_cameras(carla, boxes):
    """[(set, camera, {method: abs_rel})] for one box type."""
    out = []
    for s, r in carla["results"].items():
        if boxes in r:
            for cam, d in r[boxes]["per_camera"].items():
                out.append(
                    (
                        s,
                        cam,
                        {m: d[m]["abs_rel"] for m in METHODS4},
                        d[METHODS4[0]]["n"],
                    )
                )
    return out


def fig_carla(carla, run):
    modes = [b for b in ("yolo", "gt") if carla_cameras(carla, b)]
    use = (
        ["gt", "yolo"]
        if all(carla_cameras(carla, b) for b in ("gt", "yolo"))
        else modes[:1]
    )
    fig, axs = plt.subplots(len(use), 1, figsize=(15, 5.8 * len(use)), squeeze=False)
    for ax, b in zip(axs[:, 0], use):
        rows = carla_cameras(carla, b)
        w = 0.2
        for k, m in enumerate(METHODS4):
            ax.bar(
                np.arange(len(rows)) + (k - 1.5) * w,
                [r[2][m] for r in rows],
                w,
                color=MCOL[m],
                label=m,
            )
        for i, r in enumerate(rows):
            m = min(METHODS4, key=lambda q: r[2][q])
            ax.text(
                i + (METHODS4.index(m) - 1.5) * w,
                r[2][m] + 0.005,
                f"{r[2][m]:.3f}",
                ha="center",
                va="bottom",
                fontsize=FS,
                fontweight="bold",
                bbox=BOX,
            )
        ax.set_xticks(
            range(len(rows)),
            [f"{r[1].replace('carla_', '')}\n(n={r[3]})" for r in rows],
            fontsize=FS - 1 if len(rows) > 9 else FS,
        )
        ax.set_ylabel("AbsRel (tỉ lệ, không thứ nguyên)")
        ax.set_xlabel("Camera CARLA (tên bỏ tiền tố 'carla_'; n = số vật thể)")
        ax.set_title(
            f"CARLA (THĂM DÒ) - AbsRel theo camera, hộp {'GT' if b == 'gt' else 'YOLO'}; số trên cột = phương pháp tốt nhất"
        )
        ax.set_ylim(0, ax.get_ylim()[1] * 1.2)
        ax.legend(ncol=4, loc="upper left")
    fig.tight_layout()
    fig.savefig(run / "fig_carla_cameras.png", dpi=DPI)
    plt.close(fig)


# ------------------------------------------------------------------ tables
def f4(x):
    return "-" if x is None else f"{x:.4f}"


def ci(d):
    return f"{d['est']:.4f} [{d['lo']:.4f}; {d['hi']:.4f}]"


def table(title, source, status, head, rows, note=""):
    s = f"### {title}\n\nNguồn: `{source}` - trạng thái: **{status}**\n\n"
    if note:
        s += note + "\n\n"
    s += "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n"
    s += "".join("| " + " | ".join(str(c) for c in r) + " |\n" for r in rows)
    return s + "\n"


def build_tables(J, S):
    rep, acc, sel, lodo, conf, car = (
        J[k] for k in ("repeat", "accuracy", "select", "lodo", "confirm", "carla")
    )
    T = []
    classes = list(acc["a1"]["per_class"])
    # T1
    T.append(
        table(
            "T1 - Chiều cao H theo lớp (A1)",
            S["accuracy"] + " :: a1.per_class",
            "SECONDARY",
            [
                "Lớp",
                "n",
                "dim_h (m)",
                "H center (m)",
                "H near (m)",
                "d_center (m)",
                "d_near (m)",
                "l/2 (m)",
            ],
            [
                [
                    c,
                    v["n"],
                    f4(v["dim_h_median"]),
                    f4(v["H_center"]),
                    f4(v["H_near"]),
                    f4(v["d_center"]),
                    f4(v["d_near"]),
                    f4(v["half_l_median"]),
                ]
                for c, v in acc["a1"]["per_class"].items()
            ],
        )
    )
    # T2
    rb, rows = acc["a1"]["ratio_by_bin"], []
    for c in classes:
        for b in rb["near"].get(c, {}):
            n, ce = rb["near"][c][b], rb["center"].get(c, {}).get(b)
            rows.append(
                [c, b, n["n"], f4(n["mean"]), f4(n["median"])]
                + ([ce["n"], f4(ce["mean"]), f4(ce["median"])] if ce else ["-"] * 3)
            )
    T.append(
        table(
            "T2 - Tỉ lệ chiều cao hộp / chiều cao thật theo bin khoảng cách (m), hai tham chiếu",
            S["accuracy"] + " :: a1.ratio_by_bin",
            "SECONDARY",
            [
                "Lớp",
                "Bin (m)",
                "n near",
                "TB near",
                "Trung vị near",
                "n center",
                "TB center",
                "Trung vị center",
            ],
            rows,
        )
    )
    # T3
    rows = []
    for ref in REFS:
        r = rep["r2"][ref]
        allv = r["all"]["abs_rel"]
        n1 = r["curve"][0]
        rows.append(
            [
                ref,
                "AbsRel N=1 (TB; CI 2,5-97,5 %)",
                f"{n1['abs_rel_mean']:.4f} [{n1['abs_rel_p2_5']:.4f}; {n1['abs_rel_p97_5']:.4f}]",
            ]
            + [""] * (len(classes) - 1 + 0)
        )
        rows.append(
            [ref, "AbsRel dùng toàn bộ tập khớp", f4(allv)] + [""] * (len(classes) - 1)
        )
        rows.append(
            [ref, "CV% của H tại N=1"]
            + [f"{c}: {r['per_class'][c][0]['cv_pct']:.4f}" for c in r["per_class"]][
                : len(classes)
            ]
        )
        rows.append(
            [ref, f"N tối thiểu để CV < {rep['r2']['cv_target_pct']} %"]
            + [
                f"{c}: {r['min_N_cv_below_target'][c]}"
                for c in r["min_N_cv_below_target"]
            ][: len(classes)]
        )
    wid = max(len(x) for x in rows)
    rows = [x + [""] * (wid - len(x)) for x in rows]
    T.append(
        table(
            "T3 - R2: độ lặp lại của H theo số mẫu N (CV, N tối thiểu, AbsRel N=1 so với toàn bộ)",
            S["repeat"] + " :: r2",
            "SECONDARY",
            [
                "Tham chiếu",
                "Đại lượng",
                "Giá trị / lớp 1",
                "lớp 2",
                "lớp 3",
                "lớp 4",
                "lớp 5",
                "lớp 6",
            ][:wid],
            rows,
            rep["r2"]["note"],
        )
    )
    # T4
    T.append(
        table(
            "T4 - R3: H theo ngày ghi (cluster bootstrap 95 %)",
            S["repeat"] + " :: r3.rows",
            "SECONDARY",
            [
                "Tham chiếu",
                "Lớp",
                "Ngày",
                "n",
                "n cụm",
                "H (m)",
                "CI thấp",
                "CI cao",
                "Lệch so D1 (%)",
            ],
            [
                [
                    r["ref"],
                    r["cls"],
                    r["day"],
                    r["n"],
                    r["n_clusters"],
                    f4(r["H"]),
                    f4(r["lo"]),
                    f4(r["hi"]),
                    f"{r['dev_from_D1_pct']:.4f}",
                ]
                for r in rep["r3"]["rows"]
            ],
        )
    )
    # T5
    T.append(
        table(
            "T5 - R4: lặp lại trong track (log-sai số): bias, sigma_b, sigma_w, ICC, RC",
            S["repeat"] + " :: r4.rows",
            "SECONDARY",
            [
                "Tham chiếu",
                "Phương pháp",
                "Hộp",
                "n track",
                "n quan sát",
                "bias",
                "sigma_b",
                "sigma_w",
                "ICC",
                "RC",
            ],
            [
                [
                    r["ref"],
                    r["method"],
                    r["boxes"],
                    r["n_tracks"],
                    r["n_obs"],
                    f4(r["bias"]),
                    f4(r["sigma_between"]),
                    f4(r["sigma_within"]),
                    f4(r["icc"]),
                    f4(r["rc"]),
                ]
                for r in rep["r4"]["rows"]
            ],
        )
    )
    # T6
    rows = []
    for ref in REFS:
        a = acc["a2"][ref]
        for grp in ("all_objects", "matched_objects"):
            for k, v in a[grp].items():
                rows.append(
                    [
                        ref,
                        grp,
                        k,
                        v["n"],
                        ci(v["abs_rel"]),
                        ci(v["bias"]),
                        f4(v["mae"]["est"]),
                        f4(v["delta10"]["est"]),
                    ]
                )
        for k, v in a["paired_abs_rel_diff"].items():
            rows.append([ref, "Δ ghép cặp", k, "-", ci(v), "", "", ""])
    T.append(
        table(
            "T6 - A2: ngân sách sai số trên Val",
            S["accuracy"] + " :: a2",
            "SECONDARY",
            [
                "Tham chiếu",
                "Tập",
                "Bước",
                "n",
                "AbsRel [CI]",
                "Bias [CI]",
                "MAE (m)",
                "δ<1,10",
            ],
            rows,
            acc["a2"]["near"].get("note", "") if False else "",
        )
    )
    # T7
    rows = []
    for m in ABL:
        r = [ABL_LABEL.get(m, m)]
        for ref in REFS:
            d = sel["ablation"][ref]["yolo"].get(m)
            r += [ci(d["abs_rel"]), f4(d["bias"]["est"])] if d else ["-", "-"]
        rows.append(r)
    T.append(
        table(
            "T7 - Ablation trên Val, hộp YOLO (near và center)",
            S["select"] + " :: ablation.<ref>.yolo",
            "SECONDARY",
            [
                "Phương pháp",
                "AbsRel near [CI]",
                "Bias near",
                "AbsRel center [CI]",
                "Bias center",
            ],
            rows,
            "Cột center không có S1-YOLO-fit (chỉ chạy cho near). " + sel["note"],
        )
    )
    # T8
    rows = []
    for ref in REFS:
        for bx in ("yolo", "gt"):
            for f in FOLDS:
                x = lodo["folds"][f][ref][bx]
                rows.append(
                    [ref, bx, f, x["CAND"]["n"]]
                    + [ci(x[m]["abs_rel"]) for m in METHODS4]
                    + [ci(x["CAND"]["paired_vs_V2-M"])]
                )
            rows.append(
                [ref, bx, "Gộp (TB theo n, không CI)", "-"]
                + [f4(lodo_pooled(lodo, ref, bx, m)) for m in METHODS4]
                + ["-"]
            )
    pm, pg = lodo["pooled_near_yolo"], lodo["pooled_g_minus_v2m_near_yolo"]
    rows.append(
        [
            "near",
            "yolo",
            "Gộp (bootstrap cụm)",
            pm["n"],
            "-",
            "-",
            "-",
            "-",
            f"CAND-V2-M: {ci(pm)}; G-V2-M: {ci(pg)}",
        ]
    )
    T.append(
        table(
            "T8 - LODO theo fold và gộp (AbsRel [CI 95 %])",
            S["lodo"] + " :: folds, pooled_*",
            "PRIMARY",
            [
                "Tham chiếu",
                "Hộp",
                "Fold",
                "n",
                "V2-asis",
                "V2-M",
                "G",
                "CAND",
                "Δ CAND-V2-M [CI]",
            ],
            rows,
            "V2-asis không refit. " + " ".join(lodo["notes"][:2]),
        )
    )
    # T9
    gi = conf["gate_inputs"]
    rows = [[g, v] for g, v in conf["gates"].items()]
    T.append(
        table(
            "T9 - Cổng xác nhận (gates) và đầu vào",
            S["confirm"] + " :: gates, gate_inputs",
            "PRIMARY",
            ["Cổng", "Kết quả"],
            rows,
            f"Quyết định: **{conf['decision']}**. Bằng chứng chính: {conf['primary_evidence']}. "
            + " ".join(conf["decision_flags"]),
        )
    )
    T.append(
        table(
            "T9b - Đầu vào của cổng",
            S["confirm"] + " :: gate_inputs",
            "PRIMARY",
            ["Đầu vào", "Giá trị"],
            [
                [
                    k,
                    ci(v)
                    if isinstance(v, dict) and "est" in v
                    else (f4(v) if isinstance(v, float) else v),
                ]
                for k, v in gi.items()
            ],
        )
    )
    # T10
    rows, dd = [], conf["distance_secondary_descriptive"]
    for ref in REFS:
        d = dd["data"][ref]["yolo"]
        for m, v in d["methods"].items():
            rows.append(
                [
                    ref,
                    m,
                    d["n"],
                    d["n_clusters"],
                    ci(v["abs_rel"]),
                    ci(v["bias"]),
                    f4(v["mae"]["est"]),
                ]
            )
        for k, v in d["paired"].items():
            rows.append([ref, "Δ " + k, d["n"], d["n_clusters"], ci(v), "", ""])
    T.append(
        table(
            "T10 - Xác nhận thứ cấp (mô tả), near và center, hộp YOLO, bootstrap theo track",
            S["confirm"] + " :: distance_secondary_descriptive",
            "SECONDARY",
            [
                "Tham chiếu",
                "Phương pháp",
                "n",
                "n track",
                "AbsRel [CI]",
                "Bias [CI]",
                "MAE (m)",
            ],
            rows,
            dd["note"],
        )
    )
    # T11
    rows = []
    for bx in ("yolo", "gt"):
        for m, kinds in conf["ttc_near"][bx].items():
            for t, v in kinds.items():
                rows.append(
                    [
                        bx,
                        m,
                        t,
                        v["n_gt_ttc_frames"],
                        v["n_pred"],
                        f4(v["mae_s"]),
                        f4(v["median_abs_err_s"]),
                        f4(v["signed_mean_err_s"]),
                        f4(v["recall_warning_or_critical"]),
                    ]
                )
    cf = (
        conf["ttc_near"]["yolo_common_frames_dist_diff"]
        if "yolo_common_frames_dist_diff" in conf["ttc_near"]
        else None
    )
    T.append(
        table(
            "T11 - TTC tham chiếu near: MAE, trung vị, sai số có dấu (s), recall cảnh báo",
            S["confirm"] + " :: ttc_near",
            "SECONDARY",
            [
                "Hộp",
                "Phương pháp",
                "TTC",
                "n khung GT",
                "n dự đoán",
                "MAE (s)",
                "Trung vị |e| (s)",
                "Có dấu TB (s)",
                "Recall",
            ],
            rows,
            f"Khung chung dist-diff: n={cf['n']}, MAE CAND={f4(cf['mae_cand_s'])}, MAE V2-M={f4(cf['mae_v2m_s'])}."
            if cf
            else "",
        )
    )
    # T12
    rows = []
    for bx in ("gt", "yolo"):
        for s, cam, d, n in carla_cameras(car, bx):
            rows.append([s, bx, cam, n] + [f4(d[m]) for m in METHODS4])
    T.append(
        table(
            "T12 - CARLA: AbsRel theo camera (gt_nearest_m)",
            S["carla"] + " :: results.<set>.<box>.per_camera",
            "EXPLORATORY",
            ["Tập", "Hộp", "Camera", "n", "V2-asis", "V2-M", "G", "CAND"],
            rows,
            car["note"],
        )
    )
    # T13
    rows = []
    for ref in REFS:
        for m in ("V2-M", "G"):
            for j in ("1", "2"):
                v = rep["r5"][ref][m][j]
                rows.append(
                    ["R5 (" + S["repeat"].split("/")[0] + ")", f"{ref} {m} ±{j} px"]
                    + [f"{b}: {f4(v[b])}" for b in v]
                )
    for m, js in sel["r5"].items():
        for j, v in js.items():
            rows.append(
                ["R5 (select, near)", f"{m} ±{j} px"] + [f"{b}: {f4(v[b])}" for b in v]
            )
    r6 = sel["r6"]
    rows.append(
        [
            "R6",
            f"CAND refit {r6['n_refits']}x, {r6['frac_of_clusters']} số cụm",
            f"TB {f4(r6['mean'])}",
            f"độ lệch chuẩn {f4(r6['std'])}",
            f"fit đầy đủ {f4(r6['full_fit_abs_rel'])}",
            "",
            "",
        ]
    )
    for src, d in (("select", sel["latency_cpu"]),):
        for k, v in d.items():
            if isinstance(v, dict):
                rows.append(
                    [
                        f"Latency (ms) {src}",
                        k,
                        f"p50 {f4(v['p50_ms'])}",
                        f"p95 {f4(v['p95_ms'])}",
                        f"n {v['n']}",
                        "",
                        "",
                    ]
                )
    la = conf["latency_numpy"]
    rows.append(
        [
            "Latency (ms) confirm",
            "numpy",
            f"p50 {f4(la['p50_ms'])}",
            f"p95 {f4(la['p95_ms'])}",
            f"n {la['n']}",
            f"SV {la['n_support_vectors']}",
            f"{la['npz_bytes']} byte",
        ]
    )
    wid = max(len(r) for r in rows)
    rows = [r + [""] * (wid - len(r)) for r in rows]
    T.append(
        table(
            "T13 - R5 (nhiễu hộp ±px, sai số AbsRel theo bin), R6 (refit con), độ trễ CPU",
            f"{S['repeat']} :: r5; {S['select']} :: r5, r6, latency_cpu; {S['confirm']} :: latency_numpy",
            "SECONDARY",
            ["Mục", "Cấu hình"] + [f"Giá trị {i}" for i in range(1, wid - 1)],
            rows,
            rep["r5"]["note"],
        )
    )
    return T


def main():
    ap = argparse.ArgumentParser()
    for k, (folder, _) in INPUTS.items():
        ap.add_argument(
            "--" + k.replace("_", "-"),
            default=folder,
            help=f"run folder under outputs/ (default {folder})",
        )
    args = ap.parse_args()
    args.cfg = load_config()
    J, S = {}, {}
    for k in INPUTS:
        J[k], S[k] = load(args, k)
    run = out_dir(args.cfg, "v4_figures")
    fig_error_budget(J["accuracy"], run)
    fig_lodo(J["lodo"], run)
    fig_val_ablation(J["select"], run)
    fig_ttc_reference(J["accuracy"], run)
    fig_carla(J["carla"], run)
    head = (
        "# Bảng v4 (sinh tự động từ JSON, không dùng dữ liệu Test)\n\nNguồn: "
        + "; ".join(S.values())
        + "\n\n"
    )
    (run / "tables_v4.md").write_text(
        head + "".join(build_tables(J, S)), encoding="utf-8"
    )
    write_json(
        run / "v4_figures.json",
        dict(inputs=S, files=sorted(p.name for p in run.iterdir())),
        cfg=args.cfg,
    )
    print("wrote", run)


if __name__ == "__main__":
    main()
