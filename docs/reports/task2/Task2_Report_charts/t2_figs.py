"""Task 2 report — figures. Palette = dataviz reference categorical slots 1-6 (validated light mode, contrast WARN
-> every chart carries direct labels). Status colours only for gate pass/fail and always with a text label."""
from __future__ import annotations

import glob
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

import t2_data as D  # noqa: E402

FIG = D.HERE / "figures"
FIG.mkdir(exist_ok=True)
S = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
GOOD, BAD, WARN = "#0ca30c", "#d03b3b", "#fab219"
INK, INK2, MUTED, GRID, AXIS, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
LANE_C, OBJ_C, DEP_C, INT_C = S[0], S[1], S[2], "#d8d7d0"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.titlesize": 9, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "legend.frameon": False, "legend.fontsize": 7.5, "savefig.facecolor": "white",
})
SEQ = LinearSegmentedColormap.from_list("blue", ["#f3f7fd", "#9ec5f4", "#2a78d6", "#0d366b"])
DIV = LinearSegmentedColormap.from_list("div", ["#d95926", "#f3c3ac", "#f0efec", "#9ec5f4", "#1c5cab"])

figs: dict[str, dict] = {}


def save(fig, name, caption, sources):
    p = FIG / f"{name}.png"
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    figs[name] = {"path": p, "caption": caption, "sources": list(sources)}


def reuse(name, key, caption):
    figs[name] = {"path": D.SRC[key], "caption": caption, "sources": [key]}


def bar_labels(ax, bars, fmt="{:.3f}", inside=False, size=7):
    for b in bars:
        v = b.get_width() if b.get_width() > b.get_height() and ax.get_xlim()[1] < 1e9 and getattr(ax, "_horiz", False) else b.get_height()
        if getattr(ax, "_horiz", False):
            v = b.get_width()
            ax.text(b.get_x() + v + ax.get_xlim()[1] * 0.01, b.get_y() + b.get_height() / 2, fmt.format(v), va="center", fontsize=size, color=INK2)
        else:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + ax.get_ylim()[1] * 0.01, fmt.format(v), ha="center", va="bottom", fontsize=size, color=INK2)


def box(ax, x, y, w, h, text, fc, ec=INK2, fs=7.2, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, fontweight="bold" if bold else "normal")


def arrow(ax, x0, y0, x1, y1, c=MUTED):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=c, lw=0.9, mutation_scale=8))


def tint(hexc, a=0.22):
    c = np.array([int(hexc[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    return tuple(1 - a * (1 - c) - (1 - a) * 0 * c) if False else tuple(c * a + (1 - a))


# =============================================================== architecture / flow
def fig_architecture():
    fig, ax = plt.subplots(figsize=(7.8, 3.0)); ax.set_xlim(0, 100); ax.set_ylim(0, 40); ax.axis("off")
    box(ax, 0.5, 16, 11, 8, "Camera\n(dash-cam\n/ A73)", "#f0efec")
    box(ax, 17, 30, 24, 8.5, "LANE (Quân)\nCLRNet-R18 → mặt đường\ncán vạch · loại vạch", tint(LANE_C))
    box(ax, 17, 16, 24, 8.5, "OBJECT (Triết/Quân)\nYOLOv8s@960 + BoT-SORT\nseg mask · loại xe", tint(OBJ_C))
    box(ax, 17, 2, 24, 8.5, "DEPTH (Khang)\nDepth Anything V2-S\n(mỗi 3 frame)", tint(DEP_C))
    box(ax, 47, 23, 18, 9, "Ego corridor\n+ horizon (Quân)", tint(LANE_C))
    box(ax, 45.5, 5, 21, 12, "GeoDepth (Khang)\nZ = f·H/h + MLP\nKalman · TTC", tint(DEP_C))
    box(ax, 71, 14, 13, 10, "Fusion hook\nrisk theo làn\n(fail-closed)", "#f0efec")
    box(ax, 88.5, 14, 11, 10, "Cảnh báo\nFCW / LDW\n(OFF)", "#f0efec")
    for y in (34.2, 20.2, 6.2):
        arrow(ax, 11.6, 20, 16.7, y)
    arrow(ax, 41.3, 34, 46.7, 29.5); arrow(ax, 41.3, 20.2, 46.7, 26); arrow(ax, 41.3, 18.5, 45.2, 13.5); arrow(ax, 41.3, 6.2, 45.2, 9)
    arrow(ax, 65.3, 27, 70.7, 21); arrow(ax, 66.8, 11.5, 70.7, 17); arrow(ax, 84.3, 19, 88.2, 19)
    ax.text(77.5, 31.5, "JSONL theo frame_id\nlane_frame_v1 · track_frame_v1\ncorridor_frame_v1 · track_range_risk_v1", fontsize=6.6, color=INK2, ha="center")
    save(fig, "a_architecture", "Kiến trúc pipeline ADAS một camera: 3 component song song, ghép theo frame_id qua contract JSONL.", ["khang_doc"])


def fig_flow():
    fig, ax = plt.subplots(figsize=(7.8, 4.2)); ax.set_xlim(0, 100); ax.set_ylim(0, 48); ax.axis("off")
    rows = [
        (LANE_C, "LANE", ["CULane (133k ảnh)\nBDD100K lane attr.\nCARLA 0.9.16", "Kiểm list↔ảnh↔nhãn\n0 thiếu (133.235)", "CARLA: nhãn tự sinh\n(oracle) → gate cov≥0.90\nv1 0.29 → v6 0.99",
                  "BDD: strip vạch\nf=800 px, loại\nsolid/broken/mixed", "CULane txt\n+ CARLA culane-fmt\n+ npz strip"]),
        (OBJ_C, "OBJECT", ["BDD100K det 80k\nKITTI Tracking 21 seq\nCompCars · MIO-TCD", "Pack v1 INVALID\n(thiếu ped/moto/bike)\n→ v2 + SHA gate", "Đổi tên lớp 2018→10 lớp\nmask = vùng liên thông\nsemantic map",
                   "Crop xe theo bbox\nchia val theo mẫu xe\n50% ảnh suy giảm", "YOLO txt + data.yaml\n+ cls folders\n+ sha256.json"]),
        (DEP_C, "DEPTH", ["KITTI Object 7.481 ảnh\n40.570 vật thể\n+ CARLA Town10HD", "Split theo NGÀY\n(nhóm calib) chống rò rỉ\ntrain g0 · val g1 · test g2+3", "GT = khoảng cách dọc\ntới góc gần nhất\nđáy box 3D",
                  "Loại xe ≥ 24/48 px\nprior theo loại\n(nuScenes bus/moto)", "object table JSON\n+ TEST_OPENED.json\n(mở test 1 lần)"]),
    ]
    heads = ["Nguồn", "Làm sạch / kiểm tra", "Gán nhãn", "Chuẩn hoá", "Xuất"]
    for j, hd in enumerate(heads):
        ax.text(11 + j * 18 + 8.1, 46.5, hd, ha="center", fontsize=7.6, fontweight="bold", color=INK2)
    for i, (c, name, steps) in enumerate(rows):
        y = 31 - i * 15
        ax.text(0, y + 5.5, name, fontsize=7.6, fontweight="bold", color=c, va="center")
        for j, t in enumerate(steps):
            x = 11 + j * 18
            box(ax, x, y, 16.2, 11, t, tint(c, 0.18), ec=c, fs=5.6)
            if j:
                arrow(ax, x - 1.6, y + 5.5, x - 0.3, y + 5.5, c)
    save(fig, "b_flow", "Quy trình làm sạch và gán nhãn dữ liệu của 3 component (checklist 1.2.5).", ["integrity"])


# =============================================================== data statistics
def fig_culane():
    v7 = D.J("v7_manifest")["derived_stats"]
    sp, lpi, sc = v7["split_counts"], v7["lanes_per_image"], v7["test_scenarios"]
    fig, axs = plt.subplots(1, 3, figsize=(8.2, 2.6), gridspec_kw={"width_ratios": [1, 1.2, 2], "wspace": 0.45})
    tot = sum(sp.values())
    b = axs[0].bar(list(sp), list(sp.values()), color=LANE_C, width=0.6)
    for r, (k, v) in zip(b, sp.items()):
        axs[0].text(r.get_x() + r.get_width() / 2, v + tot * 0.01, f"{v:,}\n{v / tot:.1%}", ha="center", va="bottom", fontsize=6.8, color=INK2)
    axs[0].set_ylim(0, max(sp.values()) * 1.3); axs[0].set_title("(a) Split"); axs[0].set_yticks([])
    ks = sorted(lpi["train"], key=int); tr = sum(lpi["train"].values())
    b = axs[1].bar(ks, [lpi["train"][k] for k in ks], color=LANE_C, width=0.6)
    for r, k in zip(b, ks):
        axs[1].text(r.get_x() + r.get_width() / 2, r.get_height() + tr * 0.005, f"{lpi['train'][k] / tr:.1%}", ha="center", va="bottom", fontsize=6.8, color=INK2)
    axs[1].set_title("(b) Số làn / ảnh (train)"); axs[1].set_yticks([]); axs[1].set_xlabel("số làn có nhãn")
    order = sorted(sc, key=lambda k: -sc[k]); st = sum(sc.values())
    b = axs[2].barh(order, [sc[k] for k in order], color=LANE_C, height=0.6); axs[2]._horiz = True
    axs[2].invert_yaxis(); axs[2].set_title("(c) Scenario test"); axs[2].set_xlim(0, max(sc.values()) * 1.25); axs[2].set_xticks([])
    for r, k in zip(b, order):
        axs[2].text(r.get_width() + st * 0.004, r.get_y() + r.get_height() / 2, f"{sc[k]:,} ({sc[k] / st:.1%})", va="center", fontsize=6.8, color=INK2)
    for a in axs:
        a.grid(False)
    save(fig, "c_culane", "CULane: chia split, phân bố số làn/ảnh và phân bố scenario trên test (lệch mạnh: normal 27,7% vs curve 1,2%).", ["v7_manifest"])


def fig_bdd():
    st = D.J("bdd_stats"); names = st["classes"]; tr = np.array(st["train"]["instances"]); va = np.array(st["val"]["instances"])
    order = np.argsort(-tr)
    fig, ax = plt.subplots(figsize=(7.8, 2.9))
    y = np.arange(len(names))
    ax.barh(y - 0.2, tr[order] / tr.sum() * 100, 0.38, color=OBJ_C, label=f"train ({tr.sum():,} box)")
    ax.barh(y + 0.2, va[order] / va.sum() * 100, 0.38, color=S[0], label=f"val ({va.sum():,} box)")
    for i, k in enumerate(order):
        ax.text(tr[k] / tr.sum() * 100 + 0.6, i - 0.2, f"{tr[k]:,} · {tr[k] / tr.sum():.2%}", va="center", fontsize=6.6, color=INK2)
    ax.set_yticks(y, [names[k] for k in order]); ax.invert_yaxis(); ax.set_xlabel("% số box"); ax.set_xlim(0, 75)
    ax.legend(loc="lower right")
    save(fig, "d_bdd", "BDD100K detection (pack v2): phân bố box theo lớp. car chiếm "
         f"{tr[2] / tr.sum():.1%}, train chỉ {tr[5]:,} box ({tr[5] / tr.sum():.3%}) — mất cân bằng ~{tr.max() / tr[5]:,.0f}×.", ["bdd_stats"])


def fig_kitti_obj():
    o = D.J("k_objects")
    fig, axs = plt.subplots(1, 2, figsize=(7.8, 2.4), gridspec_kw={"width_ratios": [1, 2]})
    cls = o["eval_vehicle_by_class"]; tot = sum(cls.values())
    b = axs[0].bar(list(cls), list(cls.values()), color=DEP_C, width=0.55)
    for r, v in zip(b, cls.values()):
        axs[0].text(r.get_x() + r.get_width() / 2, v + tot * 0.01, f"{v:,}\n{v / tot:.1%}", ha="center", va="bottom", fontsize=6.8, color=INK2)
    axs[0].set_ylim(0, max(cls.values()) * 1.35); axs[0].set_yticks([]); axs[0].set_title("(a) Xe đánh giá theo lớp")
    bins = ["0-10", "10-20", "20-30", "30-50", ">50"]; splits = ["train", "val", "test"]
    x = np.arange(len(bins))
    for i, s in enumerate(splits):
        n = sum(o["eval_vehicle_by_split_bin"].get(f"{s}|{b_}", 0) for b_ in bins)
        axs[1].bar(x + (i - 1) * 0.27, [o["eval_vehicle_by_split_bin"].get(f"{s}|{b_}", 0) / n * 100 for b_ in bins], 0.27, color=S[i], label=f"{s} (n={n:,})")
    axs[1].set_xticks(x, [f"{b_} m" for b_ in bins]); axs[1].set_ylabel("% trong split"); axs[1].legend(ncol=3, loc="upper left")
    axs[1].set_title("(b) Phân bố khoảng cách theo split (chia theo ngày)")
    save(fig, "e_kitti", "KITTI Object cho module khoảng cách (Khang): lớp xe và phân bố khoảng cách theo split.", ["k_objects"])


def fig_a73():
    rows = json.loads(D.SRC["a73_clips"].read_text(encoding="utf-8"))
    groups = {"Điện thoại A73\n(drive 04/10)": [r for r in rows if r["file"].startswith("drive_20261004/raw")],
              "Dashcam\n(drive 04/10)": [r for r in rows if r["file"].startswith("drive_20261004/dashcam")],
              "Thử app A73\n(03/10)": [r for r in rows if not r["file"].startswith("drive_")]}
    fig, axs = plt.subplots(1, 2, figsize=(7.8, 2.2))
    names = list(groups); mins = [sum(r["min"] or 0 for r in g) for g in groups.values()]; gbs = [sum(r["gb"] for r in g) for g in groups.values()]
    for ax, vals, lab, fmt in ((axs[0], mins, "phút video", "{:.0f} phút"), (axs[1], gbs, "GB", "{:.1f} GB")):
        b = ax.barh(names, vals, color=S[3], height=0.55); ax.invert_yaxis(); ax.set_xlabel(lab); ax.set_xlim(0, max(vals) * 1.3)
        for r, v, g in zip(b, vals, groups.values()):
            ax.text(v + max(vals) * 0.01, r.get_y() + r.get_height() / 2, fmt.format(v) + f" · {len(g)} clip", va="center", fontsize=6.8, color=INK2)
    axs[1].set_yticks([])
    save(fig, "f_a73", "Dữ liệu offline tự thu (Samsung A73 + dashcam, tuyến TP.HCM – Vũng Tàu, ngày và đêm).", ["a73_clips"])


# =============================================================== imbalance
def fig_imbalance():
    st = D.J("bdd_stats"); names = st["classes"]; b0 = np.array(st["train"]["instances"]); b1 = np.array(st["train_rfs"]["instances"])
    have_imb = D.SRC["imb"].exists()
    fig, axs = plt.subplots(1, 3 if have_imb else 2, figsize=(9.2, 3.1),
                            gridspec_kw={"width_ratios": [1.5, 1, 1.1] if have_imb else [1.5, 1], "wspace": 0.55})
    order = np.argsort(b0)
    r = (b1 / b0)[order]
    bars = axs[0].barh(np.arange(10), r, color=[OBJ_C if v > 1.5 else "#f3c3ac" for v in r], height=0.6)
    axs[0].axvline(1, color=AXIS, lw=0.8)
    for i, (bb, k) in enumerate(zip(bars, order)):
        axs[0].text(bb.get_width() + 0.03, i, f"×{r[i]:.2f}  ({b0[k]:,}→{b1[k]:,})", va="center", fontsize=6.3, color=INK2)
    axs[0].set_yticks(np.arange(10), [names[k] for k in order]); axs[0].set_xlim(0, 3.6); axs[0].set_xlabel("số box sau / trước RFS")
    axs[0].set_title("(a) Object: RFS")
    fc = json.loads((D.INX / "dz_rv3_h3_bdd_20261003/c15_run1/seed0/fit.json").read_text(encoding="utf-8"))["class_counts"]
    D.SRC["c15_fit0"] = D.INX / "dz_rv3_h3_bdd_20261003/c15_run1/seed0/fit.json"
    labs = ["solid\nsingle", "solid\ndouble", "broken\nsingle", "broken\ndouble", "mixed\ndouble"]
    keep = [i for i, v in enumerate(fc) if v > 0]
    nat = np.array([fc[i] for i in keep], float); nat /= nat.sum()
    bal = np.full(len(keep), 1 / len(keep))
    x = np.arange(len(keep))
    axs[1].bar(x - 0.2, nat * 100, 0.38, color="#f3c3ac", label="tự nhiên")
    axs[1].bar(x + 0.2, bal * 100, 0.38, color=LANE_C, label="oversample 1/count")
    for i in range(len(keep)):
        axs[1].text(i - 0.2, nat[i] * 100 + 1, f"{nat[i]:.1%}", ha="center", fontsize=6.2, color=INK2, rotation=90, va="bottom")
    axs[1].set_xticks(x, [labs[i] for i in keep], fontsize=6.5); axs[1].set_ylabel("% mẫu mỗi epoch"); axs[1].set_ylim(0, 70)
    axs[1].legend(loc="upper left"); axs[1].set_title("(b) Lane: loại vạch")
    if have_imb:
        im = D.J("imb")["results"]
        a, u = im["C16_oversampled"]["calibration"], im["C16U_uniform"]["calibration"]
        ms = [("macro recall", "macro_recall_type"), ("type acc", "type_accuracy"), ("coverage", "coverage")]
        x = np.arange(len(ms))
        b1_ = axs[2].bar(x - 0.2, [u[k] for _, k in ms], 0.38, color="#f3c3ac", label="không oversample")
        b2_ = axs[2].bar(x + 0.2, [a[k] for _, k in ms], 0.38, color=LANE_C, label="oversample (C16)")
        for bb in list(b1_) + list(b2_):
            axs[2].text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 0.002, f"{bb.get_height():.3f}", ha="center", fontsize=6.2, color=INK2, rotation=90, va="bottom")
        axs[2].set_xticks(x, [m for m, _ in ms], fontsize=7); axs[2].set_ylim(0.85, 1.03); axs[2].legend(loc="lower left", fontsize=6.5)
        axs[2].set_title("(c) Lane: calibration")
        D.SRC["imb"] = D.SRC["imb"]
    save(fig, "g_imbalance", "Xử lý mất cân bằng — trước vs sau: (a) RFS tăng lớp hiếm của BDD; (b) oversampling 1/count cho loại vạch; "
         "(c) ablation 3 seed có/không oversampling, chấm trên calibration split.", ["bdd_stats", "c15_fit0"] + (["imb"] if have_imb else []))


# =============================================================== lane baselines
LANE_PAPER = {"UFLD-R18": "UFLD-R18", "LaneATT-R18": "LaneATT-R18", "RESA-R50": "RESA-R50", "CLRNet-R18": "CLRNet-R18"}


def fig_lane_paper(test):
    pv = D.J("paper")["culane_test_f1_percent"]; cols = pv["columns"]
    models = ["Canny-ROI-Hough", "LSTR", "UFLD-R18", "LaneATT-R18", "RESA-R50", "CLRNet-R18"]
    fig, axs = plt.subplots(1, 2, figsize=(7.8, 3.1), gridspec_kw={"width_ratios": [1.15, 1]})
    x = np.arange(len(models))
    ours = [test[m]["f1"] * 100 for m in models]
    paper = [pv[m][0] if m in pv else (D.J("paper")["lstr_culane_f"]["value"] * 100 if m == "LSTR" else np.nan) for m in models]
    b1 = axs[0].bar(x - 0.2, paper, 0.38, color="#c3c2b7", label="Paper (CULane test)")
    b2 = axs[0].bar(x + 0.2, ours, 0.38, color=LANE_C, label="Nhóm (CULane test)")
    for bb, v in zip(b2, ours):
        axs[0].text(bb.get_x() + bb.get_width() / 2, v + 1, f"{v:.1f}", ha="center", va="bottom", fontsize=6.2, color=INK, rotation=90)
    for bb, v in zip(b1, paper):
        if not np.isnan(v):
            axs[0].text(bb.get_x() + bb.get_width() / 2, v + 1, f"{v:.1f}", ha="center", va="bottom", fontsize=6.2, color=INK2, rotation=90)
    axs[0].set_xticks(x, [m.replace("-ROI-", "-\n").replace("-R", "\nR") for m in models], fontsize=6.4)
    axs[0].set_ylabel("F1@IoU0.5 (%)"); axs[0].set_ylim(0, 100)
    axs[0].legend(loc="upper left"); axs[0].set_title("(a) Paper vs Nhóm")
    sc = ["normal", "crowd", "hlight", "shadow", "noline", "arrow", "curve", "night"]
    pm = ["UFLD-R18", "LaneATT-R18", "RESA-R50", "CLRNet-R18"]
    M = np.array([[test[m]["scen"][s] * 100 - pv[m][cols.index(s)] for s in sc] for m in pm])
    im = axs[1].imshow(M, cmap=DIV, vmin=-8, vmax=8, aspect="auto")
    for i in range(len(pm)):
        for j in range(len(sc)):
            axs[1].text(j, i, f"{M[i, j]:+.1f}", ha="center", va="center", fontsize=6.4, color=INK)
    axs[1].set_xticks(range(len(sc)), sc, rotation=40, fontsize=6.6); axs[1].set_yticks(range(len(pm)), pm, fontsize=6.8); axs[1].grid(False)
    axs[1].set_title("(b) Δ F1 (nhóm − paper, điểm %)")
    cb = fig.colorbar(im, ax=axs[1], fraction=0.04, pad=0.02); cb.ax.tick_params(labelsize=6)
    save(fig, "h_lane_paper", "Lane baseline: F1 trên CULane test (34.680 ảnh, evaluator chính thức) so với số công bố. "
         "Paper: Table 1 CLRNet (CVPR 2022), LSTR README. Checkpoint chọn trên val, test chỉ dùng để báo cáo.",
         ["paper", "test_clrnet", "test_ufld", "test_laneatt_dir", "test_resa_dir", "test_canny_dir", "test_lstr"])


def fig_lane_acc_lat(test, val):
    fig, ax = plt.subplots(figsize=(7.0, 2.8))
    for i, r in enumerate(val):
        m = r["model"].replace(" Transformer", "")
        tm = "LSTR" if m.startswith("LSTR") else m
        x, y = float(r["p50_latency_ms"]), test[tm]["f1"] * 100
        ax.scatter([x], [y], s=34, color=S[i % 6], zorder=3, edgecolor="white", linewidth=0.8)
        off = {"CLRNet-R18": (10, 8), "LaneATT-R18": (-78, 6), "UFLD-R18": (10, -14), "RESA-R50": (-30, 8)}.get(tm, (8, -3))
        ax.annotate(f"{tm}: {y:.1f}% · {float(r['fps']):.0f} FPS", (x, y), xytext=off, textcoords="offset points", fontsize=6.6, color=INK2,
                    arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.6))
    ax.set_xlabel("độ trễ p50 (ms/ảnh, RTX 5060 Ti, batch 1)"); ax.set_ylabel("F1 CULane test (%)"); ax.set_xlim(0, 27); ax.set_ylim(0, 92)
    save(fig, "i_lane_acclat", "Đánh đổi độ chính xác – tốc độ của 6 baseline lane. CLRNet-R18 ở góc tốt nhất (F1 cao, < 10 ms).", ["lane_matrix", "test_clrnet"])


def fig_lane_scen(test):
    models = ["CLRNet-R18", "RESA-R50", "LaneATT-R18", "UFLD-R18", "LSTR", "Canny-ROI-Hough"]
    sc = ["normal", "crowd", "hlight", "shadow", "noline", "arrow", "curve", "night"]
    M = np.array([[test[m]["scen"][s] * 100 for s in sc] for m in models])
    fig, ax = plt.subplots(figsize=(7.4, 2.5))
    im = ax.imshow(M, cmap=SEQ, vmin=0, vmax=100, aspect="auto")
    for i in range(len(models)):
        for j in range(len(sc)):
            ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=6.6, color="white" if M[i, j] > 60 else INK)
    ax.set_xticks(range(len(sc)), sc); ax.set_yticks(range(len(models)), models); ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02).ax.tick_params(labelsize=6)
    save(fig, "j_lane_scen", "F1 (%) theo scenario trên CULane test. Điểm yếu chung: no-line, curve, night, dazzle (hlight).",
         ["test_clrnet", "test_ufld", "test_laneatt_dir", "test_resa_dir", "test_canny_dir", "test_lstr"])


# =============================================================== lane proposed method
def fig_lane_method():
    fig, ax = plt.subplots(figsize=(7.8, 3.0)); ax.set_xlim(0, 100); ax.set_ylim(0, 36); ax.axis("off")
    box(ax, 0.5, 13, 11, 9, "Frame\n(+ camera\nprofile)", "#f0efec")
    box(ax, 16, 23, 17, 9, "CLRNet-R18\n(fine-tune CARLA\nFT1 → FT1r4)", tint(LANE_C))
    box(ax, 38, 23, 17, 9, "Chiếu mặt đường\nfit 3–15 m (G2)\nbiên trái/phải", tint(LANE_C))
    box(ax, 60, 23, 17, 9, "Crossing FSM\nhold · hysteresis\nUNKNOWN fail-closed", tint(LANE_C))
    box(ax, 16, 4, 17, 9, "Strip vạch dọc biên\n(ảnh chiếu f=800)", tint(LANE_C))
    box(ax, 38, 4, 17, 9, "Luật C4 (bội số)\n+ veto paint-frac\n(C10)", tint(LANE_C))
    box(ax, 60, 4, 17, 9, "CNN 3-seed ensemble\nsolid/broken/mixed\n(C12 → C16)", tint(LANE_C))
    box(ax, 82, 13, 17, 10, "lane_frame_v1\ncrossing + loại vạch\n+ corridor", "#f0efec")
    arrow(ax, 11.6, 17.5, 15.8, 27.5); arrow(ax, 11.6, 17.5, 15.8, 8.5)
    arrow(ax, 33.2, 27.5, 37.8, 27.5); arrow(ax, 55.2, 27.5, 59.8, 27.5); arrow(ax, 33.2, 8.5, 37.8, 8.5); arrow(ax, 55.2, 8.5, 59.8, 8.5)
    arrow(ax, 77.2, 27.5, 81.8, 20); arrow(ax, 77.2, 8.5, 81.8, 16); arrow(ax, 46.5, 22.8, 24.5, 13.3, MUTED)
    save(fig, "k_lane_method", "Phương pháp đề xuất cho Lane: phát hiện cán vạch (nhánh trên) và phân loại loại vạch (nhánh dưới).", [])


def fig_carla(rounds):
    fig, axs = plt.subplots(1, 2, figsize=(7.8, 2.8), sharey=False)
    names = [f"{m}\n{v.split(' · ')[1]}" for m, v, _, _ in rounds]
    f1 = [c["f1"] for _, _, c, _ in rounds]; mk = [m for *_, m in rounds]
    for ax, vals, gate, t in ((axs[0], f1, 0.90, "(a) Crossing F1 (gate 0.90)"), (axs[1], mk, 0.95, "(b) Đúng loại vạch (gate 0.95)")):
        b = ax.bar(range(len(vals)), vals, color=[GOOD if v >= gate else BAD for v in vals], width=0.6)
        ax.axhline(gate, color=INK2, ls="--", lw=0.8)
        for r, v in zip(b, vals):
            ax.text(r.get_x() + r.get_width() / 2, v + 0.015, f"{v:.3f}\n{'PASS' if v >= gate else 'FAIL'}", ha="center", fontsize=6.2, color=INK2)
        ax.set_xticks(range(len(vals)), names, fontsize=6.2); ax.set_ylim(0, 1.18); ax.set_title(t)
    save(fig, "l_carla", "Đánh giá one-shot trên 7 map CARLA chưa thấy (mỗi map chạy đúng 1 lần sau khi freeze), MỖI map bằng model của vòng tương ứng "
         "(crossing FT1r2/FT1r3a/FT1r4; nhãn C7/C13 là model loại vạch). Model cuối FT1r4 chấm lại Town03/Town07 ở mục 4.9. Xanh = PASS, đỏ = FAIL.",
         ["dec_da", "dec_dh", "dec_dk", "dec_dn", "dec_dq", "dec_dt", "dec_du"])


def fig_marking_real():
    c13, c14 = D.J("bdd_c13")["strata"]["all"], D.J("bdd_c14")["strata"]["all"]; c16 = D.J("h3_c16")
    fig, axs = plt.subplots(1, 3, figsize=(8.6, 2.9), gridspec_kw={"width_ratios": [0.9, 1.5, 1.3], "wspace": 0.8})
    h3b = D.J("h3b")
    v = [c13["type_accuracy"], c14["type_accuracy"], c16["strata"]["all"]["type_accuracy"], h3b["test_all"]["type_accuracy"]]
    b = axs[0].bar(["C13\nval", "C14\nval", "C16\ntest 1", f"C16b\ntest 2"], v, color=[BAD, S[0], WARN, GOOD], width=0.6)
    lo, hi = h3b["bootstrap_95ci"]["type_accuracy"]
    axs[0].errorbar(3, v[3], yerr=[[v[3] - lo], [hi - v[3]]], color=INK, capsize=2, lw=0.8)
    axs[0].axhline(0.95, color=INK2, ls="--", lw=0.8)
    for r, x in zip(b, v):
        axs[0].text(r.get_x() + r.get_width() / 2, x + 0.012, f"{x:.3f}", ha="center", fontsize=6.2, color=INK2)
    axs[0].set_ylim(0.5, 1.02); axs[0].set_title("(a) BDD ảnh thật"); axs[0].tick_params(axis="x", labelsize=6.4)
    conf = c16["confusion"]
    gts = sorted({k.split(" -> ")[0] for k in conf}, key=lambda g: -sum(v_ for k, v_ in conf.items() if k.startswith(g + " ->")))[:5]
    preds = ["broken/single", "solid/single", "solid/double", "None/None"]
    M = np.array([[conf.get(f"{g} -> {p}", 0) for p in preds] for g in gts], float)
    Mn = M / M.sum(1, keepdims=True)
    axs[1].imshow(Mn, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
    for i in range(len(gts)):
        for j in range(len(preds)):
            axs[1].text(j, i, f"{Mn[i, j]:.2f}\n({int(M[i, j]):,})", ha="center", va="center", fontsize=5.6, color="white" if Mn[i, j] > 0.55 else INK)
    axs[1].set_xticks(range(len(preds)), ["broken", "solid", "solid\ndouble", "không\nquyết"], fontsize=6.3)
    axs[1].set_yticks(range(len(gts)), [g.replace("single ", "1 ").replace("double ", "2 ") for g in gts], fontsize=6.3); axs[1].grid(False)
    axs[1].set_title("(b) Ma trận nhầm lẫn C16 (test)")
    st = c16["strata"]; keys = [k for k in st if k.startswith(("timeofday=", "weather=")) and "undefined" not in k and st[k]["frames_gt"] >= 100]
    keys.sort(key=lambda k: st[k]["type_accuracy"])
    b = axs[2].barh([k.split("=")[1] for k in keys], [st[k]["type_accuracy"] for k in keys], color=S[0], height=0.6)
    axs[2].axvline(0.95, color=INK2, ls="--", lw=0.8)
    for r, k in zip(b, keys):
        axs[2].text(r.get_width() + 0.003, r.get_y() + r.get_height() / 2, f"{st[k]['type_accuracy']:.3f} (n={st[k]['frames_gt']:,})", va="center", fontsize=6, color=INK2)
    axs[2].set_xlim(0.85, 1.03); axs[2].set_title("(c) Theo thời điểm / thời tiết")
    save(fig, "m_marking_real", "Phân loại loại vạch trên ảnh thật BDD100K: tiến trình C13→C14→C16→C16b (lần chấm 2, thanh lỗi = CI95 bootstrap), "
         "ma trận nhầm lẫn và độ bền theo điều kiện (b, c: C16 lần 1).",
         ["bdd_c13", "bdd_c14", "h3_c16", "h3b"])


def fig_marking_curves():
    fig, ax = plt.subplots(figsize=(7.0, 2.5))
    for s in (0, 1, 2):
        h = json.loads((D.INX / f"dz_rv3_h3_bdd_20261003/c15_run1/seed{s}/fit.json").read_text(encoding="utf-8"))["history"]
        ax.plot([e["epoch"] for e in h], [e["calib"]["macro_recall_type"] for e in h], color=LANE_C, lw=1.6, alpha=0.5 + 0.25 * (s == 0),
                label="có oversample (C15)" if s == 0 else None)
    p = D.INX / "dz_rv3_h3_bdd_20261003/imbalance_ablation_v1/c15u_run1"
    for s in (0, 1, 2):
        f = p / f"seed{s}" / "fit.json"
        if f.exists():
            h = json.loads(f.read_text(encoding="utf-8"))["history"]
            ax.plot([e["epoch"] for e in h], [e["calib"]["macro_recall_type"] for e in h], color=S[1], lw=1.6, alpha=0.6, ls="--",
                    label="không oversample (C15U)" if s == 0 else None)
    ax.set_xlabel("epoch"); ax.set_ylabel("macro recall loại vạch\n(calibration)"); ax.legend(loc="lower right")
    save(fig, "n_marking_curves", "Đường metric theo epoch của CNN loại vạch (3 seed mỗi biến thể), chấm trên calibration split.", ["c15_fit0"])


# =============================================================== object
DET = ["yolov10s", "yolo11s", "yolov8s"]


def fig_det(res):
    names = list(res["yolov8s"]["metrics_val"]["per_class_mAP50_95"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.8, 3.0), gridspec_kw={"width_ratios": [1, 2.4]})
    x = np.arange(3)
    a1.bar(x - 0.2, [res[m]["metrics_val"]["mAP50"] for m in DET], 0.38, color="#c3c2b7", label="mAP50")
    b = a1.bar(x + 0.2, [res[m]["metrics_val"]["mAP50_95"] for m in DET], 0.38, color=OBJ_C, label="mAP50-95")
    for r in b:
        a1.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.01, f"{r.get_height():.3f}", ha="center", fontsize=6.6, color=INK2)
    a1.set_xticks(x, DET, fontsize=7); a1.set_ylim(0, 0.65); a1.legend(loc="upper left"); a1.set_title("(a) BDD val @640")
    y = np.arange(len(names))
    for j, m in enumerate(DET):
        a2.barh(y + (j - 1) * 0.27, [res[m]["metrics_val"]["per_class_mAP50_95"][c] for c in names], 0.27, color=S[j], label=m)
    for i, c in enumerate(names):
        a2.text(max(res[m]["metrics_val"]["per_class_mAP50_95"][c] for m in DET) + 0.01, i, f"{res['yolov8s']['metrics_val']['per_class_mAP50_95'][c]:.3f}",
                va="center", fontsize=6.2, color=INK2)
    a2.set_yticks(y, names); a2.invert_yaxis(); a2.set_xlabel("mAP50-95 (nhãn = yolov8s)"); a2.legend(loc="lower right"); a2.set_xlim(0, 0.6)
    a2.set_title("(b) Theo lớp")
    save(fig, "o_det_map", "3 detector cùng protocol v1 (50 epoch, imgsz 640, SGD, seed 17) trên BDD100K val (10.000 ảnh).", [f"r_{m}" for m in DET])


def fig_det_curves():
    fig, axs = plt.subplots(1, 3, figsize=(7.8, 2.4))
    for j, m in enumerate(DET):
        c = D.yolo_curve(f"csv_{m}")
        axs[0].plot(c["epoch"], c["map"], color=S[j], lw=1.5, label=m)
        axs[1].plot(c["epoch"], c["box"], color=S[j], lw=1.5)
        axs[2].plot(c["epoch"], c["vbox"], color=S[j], lw=1.5)
    for a, t in zip(axs, ["(a) val mAP50-95", "(b) train box loss", "(c) val box loss"]):
        a.set_title(t); a.set_xlabel("epoch")
    axs[0].legend(loc="lower right")
    save(fig, "p_det_curves", "Đường học của 3 detector (results.csv của Ultralytics): metric và loss theo epoch; val loss không tăng lại (không overfit). "
         "Loss của YOLOv10 cộng 2 nhánh gán nhãn (one-to-many + one-to-one) nên mức tuyệt đối không so trực tiếp với YOLO11/YOLOv8.",
         [f"csv_{m}" for m in DET])


def fig_det_versions():
    fp = D.J("trk_protocol")["experiments"]["yolov8s_ft960"]["bdd_val_map50_95"]; vn = D.J("vn_proxy")
    vs = [("v1 @640", fp["v1@640"], None), ("v1 @960", fp["v1@960"], vn["v1@960 (pipeline)"]["motorcycle_share_of_two_wheelers"]),
          ("ft @960", D.variant_map("log_ft960")["mAP50_95"], vn["ft960"]["motorcycle_share_of_two_wheelers"]),
          ("ft + RFS", D.variant_map("log_rfs")["mAP50_95"], vn["D1 ft960+RFS"]["motorcycle_share_of_two_wheelers"]),
          ("ft + A73 silver", D.variant_map("log_a73")["mAP50_95"], vn["D3 ft960+A73silver"]["motorcycle_share_of_two_wheelers"]),
          ("ft + silver v2", D.variant_map("log_a73b")["mAP50_95"], vn["D3b silver v2 (keep pedestrians)"]["motorcycle_share_of_two_wheelers"])]
    fig, axs = plt.subplots(1, 2, figsize=(7.8, 2.6))
    b = axs[0].bar(range(len(vs)), [v[1] for v in vs], color=[OBJ_C if i in (0, 1) else "#f3c3ac" for i in range(len(vs))], width=0.6)
    for r, v in zip(b, vs):
        axs[0].text(r.get_x() + r.get_width() / 2, v[1] + 0.002, f"{v[1]:.3f}", ha="center", fontsize=6.6, color=INK2)
    axs[0].set_ylim(0.28, 0.345); axs[0].set_xticks(range(len(vs)), [v[0] for v in vs], rotation=25, fontsize=6.6); axs[0].set_title("(a) BDD val mAP50-95")
    vv = vs[1:]
    b = axs[1].bar(range(len(vv)), [v[2] * 100 for v in vv], color=[OBJ_C if i == 0 else "#f3c3ac" for i in range(len(vv))], width=0.6)
    keys = ["v1@960 (pipeline)", "ft960", "D1 ft960+RFS", "D3 ft960+A73silver", "D3b silver v2 (keep pedestrians)"]
    for r, v, k in zip(b, vv, keys):
        axs[1].text(r.get_x() + r.get_width() / 2, v[2] * 100 + 1.5, f"{v[2]:.0%}", ha="center", fontsize=6.6, color=INK2)
        axs[1].text(r.get_x() + r.get_width() / 2, 4, f"ped {vn[k]['pedestrian']}\nbic {vn[k]['bicycle']}", ha="center", fontsize=5.6, color="white")
    axs[1].set_ylim(0, 112); axs[1].set_xticks(range(len(vv)), [v[0] for v in vv], rotation=25, fontsize=6.6)
    axs[1].set_title("(b) A73 VN: tỉ lệ DỰ ĐOÁN motorcycle / xe 2 bánh (không có GT)")
    save(fig, "q_det_versions", "Các phiên bản Detection: tăng imgsz 960 là cải tiến được chọn. (b) chỉ là tỉ lệ dự đoán trên 400 frame A73, không có nhãn: "
         "bản fine-tune bằng nhãn silver A73 đạt 100% vì KHÔNG còn dự đoán bicycle nào và số pedestrian giảm mạnh (số trong cột) — đây là dấu hiệu sụp lớp, "
         "không phải cải thiện; các bản fine-tune vì vậy không được chọn khi chưa có tập A73 do người gán nhãn.",
         ["trk_protocol", "vn_proxy", "log_ft960", "log_rfs", "log_a73", "log_a73b"])


def fig_trackers():
    td = D.J("trk_dev")
    TR = [("botsort960_ultralytics", "BoT-SORT"), ("ocsort", "OC-SORT"), ("deepocsort", "Deep OC-SORT"), ("botsort_ul_reid", "BoT-SORT+ReID")]
    hot = {(a, c): D.hota(k) for (a, c), k in {("ByteTrack @640", "Car"): "hota_byte_car", ("ByteTrack @640", "Pedestrian"): "hota_byte_ped",
                                                ("BoT-SORT @960", "Car"): "hota_bot_car", ("BoT-SORT @960", "Pedestrian"): "hota_bot_ped"}.items()}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.8, 2.6))
    x = np.arange(4)
    b = a1.bar(x - 0.2, [td[k]["all"]["IDF1"] for k, _ in TR], 0.38, color=OBJ_C, label="IDF1")
    a1.bar(x + 0.2, [td[k]["all"]["MOTA"] for k, _ in TR], 0.38, color="#c3c2b7", label="MOTA")
    for r in b:
        a1.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.004, f"{r.get_height():.3f}", ha="center", fontsize=6.4, color=INK2)
    a1.set_xticks(x, [n for _, n in TR], fontsize=6.6, rotation=12); a1.set_ylim(0.6, 0.93); a1.legend(loc="upper right"); a1.set_title("(a) Chọn tracker (KITTI 0000–0010)")
    cats = ["Car", "Pedestrian"]; x = np.arange(2)
    for j, (a, c_) in enumerate((("ByteTrack @640", "#c3c2b7"), ("BoT-SORT @960", OBJ_C))):
        b = a2.bar(x + (j - 0.5) * 0.38, [hot[(a, c)]["HOTA"] for c in cats], 0.38, color=c_, label=a)
        for r in b:
            a2.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.01, f"{r.get_height():.3f}", ha="center", fontsize=6.6, color=INK2)
    a2.set_xticks(x, cats); a2.set_ylim(0, 0.8); a2.legend(loc="upper right"); a2.set_title("(b) HOTA held-out (0011–0020)")
    save(fig, "r_trackers", "Tracking: chọn trên split dev, báo cáo HOTA (TrackEval) trên split held-out.", ["trk_dev", "hota_bot_car", "hota_bot_ped", "hota_byte_car", "hota_byte_ped"])


def fig_latency():
    lat = D.J("latency")["models"]; ms = D.J("model_sizes")
    ML = ["yolov10s", "yolo11s", "yolov8s", "yolo11s-seg", "yolov8s-seg"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 2.4), gridspec_kw={"wspace": 0.5})
    y = np.arange(len(ML))
    a1.barh(y, [lat[m]["total"]["p50"] for m in ML], 0.55, color=OBJ_C, label="p50")
    a1.scatter([lat[m]["total"]["p95"] for m in ML], y, color=INK, s=14, zorder=3, label="p95")
    a1.axvline(12, color=INK2, ls="--", lw=0.8); a1.text(12.3, 4.45, "RT-01 p95 ≤ 12 ms", fontsize=6.4, color=INK2)
    for i, m in enumerate(ML):
        a1.text(lat[m]["total"]["p95"] + 0.4, i, f"{lat[m]['total']['p50']:.1f} / {lat[m]['total']['p95']:.1f}", va="center", fontsize=6.2, color=INK2)
    a1.set_yticks(y, ML); a1.invert_yaxis(); a1.set_xlabel("ms/ảnh (FP16)"); a1.legend(loc="center right", bbox_to_anchor=(1.0, 0.62)); a1.set_xlim(0, 30); a1.set_title("(a) Độ trễ p50 / p95")
    allm = [("clrnet-r18", LANE_C), ("ufld-r18", LANE_C), ("yolov8s", OBJ_C), ("yolov8s-seg", OBJ_C), ("yolo11s-cls-car", OBJ_C), ("depth-anything-v2-metric-outdoor-small", DEP_C)]
    b = a2.barh(range(len(allm)), [ms[k]["params"] / 1e6 for k, _ in allm], color=[c for _, c in allm], height=0.6)
    for i, (k, _) in enumerate(allm):
        a2.text(ms[k]["params"] / 1e6 + 0.5, i, f"{ms[k]['params'] / 1e6:.1f} M · {ms[k]['bytes'] / 1e6:.0f} MB", va="center", fontsize=6.2, color=INK2)
    a2.set_yticks(range(len(allm)), ["CLRNet-R18", "UFLD-R18", "YOLOv8s", "YOLOv8s-seg", "cls loại xe", "DAv2-S metric"], fontsize=6.8); a2.invert_yaxis()
    a2.set_xlabel("triệu tham số"); a2.set_xlim(0, 55); a2.set_title("(b) Kích thước model")
    save(fig, "s_latency_size", "Độ trễ từng model (300 ảnh × 3 vòng, RTX 5060 Ti, FP16) và kích thước model (tham số, MB file).", ["latency", "model_sizes"])


# =============================================================== depth
def fig_depth():
    r12, r4, r4m, test48, test = (D.J(k)["methods"] for k in ("k_val_r12", "k_val_r4", "k_val_r4m24", "k_test48", "k_test"))
    steps = [("R1 · G1 prior lớp", r12["g1_class_prior"]), ("R1 · A prior loại xe", r12["a_type_prior"]), ("R2 · DisNet", r12["disnet_ens"]),
             ("R2 · B residual", r12["b_residual_s17"]), ("R3 · B camera", r12["b_cam_ens"]), ("R4 · B-shape", r4["b_shape_ens"]),
             ("R4 · B-shape ≥24px", r4m["b_shape_ens"])]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.8, 2.9), gridspec_kw={"width_ratios": [1.2, 1]})
    v = [s[1]["overall"]["abs_rel"] for s in steps]
    b = a1.barh(range(len(steps)), v, color=[DEP_C if "B-shape" in s[0] else "#c3c2b7" for s in steps], height=0.6)
    for i, x in enumerate(v):
        a1.text(x + 0.002, i, f"{x:.4f}", va="center", fontsize=6.4, color=INK2)
    a1.set_yticks(range(len(steps)), [s[0] for s in steps], fontsize=6.6); a1.invert_yaxis(); a1.set_xlim(0, 0.17); a1.set_xlabel("AbsRel (val, thấp = tốt)")
    a1.set_title("(a) 4 vòng nghiên cứu (val)")
    tm = [("B pixel ≥24px (chưa chọn)", test["b_pixel_ens"]), ("B-shape ≥48px", test48["b_shape_ens_48"]), ("B-shape ≥24px", test["b_shape_ens_24"]),
          ("DisNet", test["disnet_ens"]), ("A prior ≥48px", test48["a_type_prior_48"]), ("A prior ≥24px", test["a_type_prior_24"]),
          ("G1 prior lớp", test["g1_class_prior"]),
          ("Metric3D-S median box", D.J("k_dense_test")["methods"]["metric3d_box_core"]), ("DAv2 median box", test["dav2_box_core"])]
    v = [m[1]["overall"]["abs_rel"] for m in tm]
    a2.barh(range(len(tm)), v, color=[DEP_C if "B-shape" in m[0] else "#c3c2b7" for m in tm], height=0.6)
    for i, x in enumerate(v):
        a2.text(x + 0.004, i, f"{x:.4f}", va="center", fontsize=6.4, color=INK2)
    a2.set_yticks(range(len(tm)), [m[0] for m in tm], fontsize=6.6); a2.invert_yaxis(); a2.set_xlim(0, 0.36); a2.set_xlabel("AbsRel (test, n=2.776)")
    a2.set_title("(b) Test KITTI (mọi phương pháp đã chấm, 2 cấu hình lọc)")
    save(fig, "t_depth", "Depth/khoảng cách (Khang): tiến trình 4 vòng trên val và mọi phương pháp đã chấm trên test KITTI Object chia theo ngày. "
         "Test đã được mở với 2 cấu hình lọc (≥24 px và ≥48 px); B pixel có AbsRel thấp nhất trên test nhưng không có điểm val nên không được chọn (chọn trên val: B-shape).",
         ["k_val_r12", "k_val_r4", "k_val_r4m24", "k_test", "k_test48", "k_dense_test"])


def fig_depth_heat():
    runs = sorted(glob.glob(str(D.KP / "e2e_outputs" / "*_par_0019_e2e_v22_pkg10"))) or sorted(glob.glob(str(D.KP / "e2e_outputs" / "*_par_0019_e2e_v1_pkg07")))
    if not runs:
        return
    maps = sorted(Path(runs[-1], "hook", "maps").glob("*.npy"))
    if not maps:
        return
    mp = maps[len(maps) // 2]
    fid = mp.stem.split("_")[-1]
    img_p = Path("E:/Đồ án/data/canonical/KITTI/Tracking/training/image_02/0019") / f"{int(fid):06d}.png"
    if not img_p.exists():
        return
    img = cv2.cvtColor(cv2.imdecode(np.fromfile(str(img_p), np.uint8), 1), cv2.COLOR_BGR2RGB)
    d = np.load(mp)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.4, 4.0))
    a1.imshow(img); a1.axis("off"); a1.set_title("(a) KITTI Tracking 0019 (frame %s)" % fid)
    im = a2.imshow(np.clip(d, 0, 80), cmap="magma_r", aspect="auto"); a2.axis("off"); a2.set_title("(b) Depth Anything V2 Metric-S (m)")
    fig.colorbar(im, ax=a2, fraction=0.025, pad=0.01).ax.tick_params(labelsize=6)
    D.SRC["depth_map"] = mp
    save(fig, "u_depth_heat", "Trực quan hoá depth heatmap (checklist 3.1.5) xuất từ pipeline end-to-end.", ["depth_map"])


# =============================================================== integration
def fig_e2e(ev):
    if not ev:
        return
    profs = [p for p in ("v1_pkg07", "v22_pkg10") if p in ev]
    lab = {"v1_pkg07": "v1 (YOLOv10s@640 + ByteTrack)", "v22_pkg10": "v2.2 (YOLOv8s@960 + BoT-SORT + mask)"}
    cues = [("size_m", "size cue"), ("fused_m", "fused"), ("temporal_m", "sau Kalman")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.8, 2.6))
    x = np.arange(len(cues))
    for j, p in enumerate(profs):
        rg = ev[p]["range"]
        b = a1.bar(x + (j - 0.5) * 0.38, [rg[c]["abs_rel"] for c, _ in cues], 0.38, color=[S[j]], label=lab[p])
        for r in b:
            a1.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.003, f"{r.get_height():.3f}", ha="center", fontsize=6.4, color=INK2)
    a1.set_xticks(x, [n for _, n in cues]); a1.set_ylabel("AbsRel khoảng cách"); a1.legend(loc="upper left", fontsize=6.3); a1.set_ylim(0, 0.22)
    a1.set_title("(a) Khoảng cách end-to-end (0018–0020)")
    for j, p in enumerate(profs):
        reps = ev[p]["_reports"]
        e50 = np.mean([r["runs"]["parallel"]["e2e_ms_from_capture"]["p50"] for r in reps]); e95 = np.mean([r["runs"]["parallel"]["e2e_ms_from_capture"]["p95"] for r in reps])
        drop = sum(r["runs"]["parallel"].get("dropped_frames", 0) for r in reps); off = sum(r["runs"]["parallel"].get("offered_frames", 0) for r in reps)
        b = a2.bar([j - 0.2, j + 0.2], [e50, e95], 0.38, color=[S[j], tint(S[j], 0.45)])
        a2.text(j - 0.2, e50 + 1.5, f"p50\n{e50:.0f}", ha="center", fontsize=6.4, color=INK2); a2.text(j + 0.2, e95 + 1.5, f"p95\n{e95:.0f}", ha="center", fontsize=6.4, color=INK2)
        a2.text(j, -14, f"bỏ {drop}/{off} frame", ha="center", fontsize=6.4, color=INK2)
    a2.axhline(66, color=INK2, ls="--", lw=0.8); a2.text(1.45, 67, "gate e2e p95 66 ms", fontsize=6.2, color=INK2, ha="right")
    a2.set_xticks(range(len(profs)), [lab[p].split(" (")[0] for p in profs]); a2.set_ylim(0, max(85, a2.get_ylim()[1] * 1.12)); a2.set_ylabel("ms (camera → kết quả)")
    a2.set_title("(b) Độ trễ toàn pipeline @10 FPS")
    save(fig, "v_e2e", "Toàn pipeline 3 module (lane + object + depth + fusion của Khang) trên KITTI 0018–0020 (ngày test), theo kịp nguồn 10 Hz của KITTI (RTX 5060 Ti, PROVISIONAL; không phải real-time 30 fps).",
         [f"e2e_{p}" for p in profs])


def fig_qual():
    def frame(p, frac):
        c = cv2.VideoCapture(str(p)); n = int(c.get(7)); c.set(1, int(n * frac)); ok, im = c.read(); c.release(); assert ok, p
        return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

    def imread(p):
        return cv2.cvtColor(cv2.imdecode(np.fromfile(str(p), np.uint8), 1), cv2.COLOR_BGR2RGB)
    bdd = imread(D.SRC["bdd_pred"]); h, w = bdd.shape[:2]
    panels = [(frame(D.SRC["a73_overlay"], 0.55), "(a) A73, Việt Nam: ego corridor + làn kề + track"),
              (imread(D.SRC["k_fig_video"]), "(b) KITTI: khoảng cách Z±σ, TTC (Khang)"),
              (bdd[: h // 2, : w // 2], "(c) BDD100K val: YOLOv8s"), (imread(D.SRC["f_carla_demo"]), "(d) CARLA Town03: crossing")]
    fig, axs = plt.subplots(2, 2, figsize=(7.8, 5.0), gridspec_kw={"hspace": 0.16, "wspace": 0.03})
    for a, (im, t) in zip(axs.flat, panels):
        a.imshow(im); a.set_title(t, fontsize=7.2, fontweight="normal"); a.axis("off")
    save(fig, "w_qualitative", "Kết quả trực quan của pipeline. Ảnh: A73 tự quay; KITTI (Geiger 2012); BDD100K (Yu 2020); CARLA 0.9.16 — dùng minh hoạ học thuật.",
         ["a73_overlay", "k_fig_video", "bdd_pred", "f_carla_demo"])


def fig_fail03():
    """Town03 failure montage (review m8): the archived 2x5 grid is only 656x594 px with unreadable burnt-in text, so show 4 tiles larger
    (text strip cropped) with readable titles. Rows 1-3 of the grid: label 'crossed' but a numeric (not-crossed) offset predicted;
    rows 4-5: prediction None -> UNKNOWN (fail-closed)."""
    im = cv2.cvtColor(cv2.imdecode(np.fromfile(str(D.SRC["f_fail03"]), np.uint8), 1), cv2.COLOR_BGR2RGB)
    H, W = im.shape[:2]
    th, tw = H / 5, W / 2
    def tile(r, c):
        y0, x0 = int(r * th + (0.24 if r == 0 else 0.17) * th), int(c * tw)  # the first grid row carries a taller text strip
        return im[y0:int((r + 1) * th - 0.12 * th), x0 + 3:int((c + 1) * tw) - 3]
    panels = [(tile(0, 0), "(a) nhãn: cán vạch · dự đoán: không cán (bỏ sót)"), (tile(1, 0), "(b) nhãn: cán vạch · dự đoán: không cán (bỏ sót)"),
              (tile(3, 0), "(c) nhãn: cán vạch · dự đoán: UNKNOWN"), (tile(3, 1), "(d) không ra làn → UNKNOWN (fail-closed)")]
    fig, axs = plt.subplots(2, 2, figsize=(7.8, 3.6), gridspec_kw={"hspace": 0.22, "wspace": 0.03})
    for a, (t, ttl) in zip(axs.flat, panels):
        a.imshow(t); a.set_title(ttl, fontsize=7.4, fontweight="normal"); a.axis("off")
    save(fig, "x_fail03", "Failure cases Town03 (CARLA, vòng 2): ở khúc cua có vạch vàng đôi, model hoặc bỏ sót lần cán vạch (a–b) "
         "hoặc trả UNKNOWN khi không chắc / không ra làn (c–d); 4 ô trích từ lưới 10 frame lỗi của vòng 2.", ["f_fail03"])


def build_all(test, val, res, ev):
    fig_architecture(); fig_flow(); fig_culane(); fig_bdd(); fig_kitti_obj(); fig_a73(); fig_imbalance()
    fig_lane_paper(test); fig_lane_acc_lat(test, val); fig_lane_scen(test); fig_lane_method(); fig_carla(D.carla_rounds())
    fig_marking_real(); fig_marking_curves()
    fig_fail03()
    fig_det(res); fig_det_curves(); fig_det_versions(); fig_trackers(); fig_latency()
    reuse("y_det_cm", "cm_yolov8s", "Ma trận nhầm lẫn chuẩn hoá của YOLOv8s trên BDD val (Ultralytics).")
    fig_depth(); fig_depth_heat()
    reuse("z_depth_bins", "k_fig_bins", "AbsRel theo dải khoảng cách trên test (hình gốc của Khang, chỉ gồm các phương pháp trong hình; không có B pixel).")
    fig_e2e(ev); fig_qual()
    return figs
