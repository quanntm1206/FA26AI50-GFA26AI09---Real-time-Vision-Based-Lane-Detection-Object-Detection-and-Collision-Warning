"""Concrete CULane failure cases of CLRNet-R18 (run clrnet_confirm_seed17, same checkpoint as Table 4), one per scenario.

Selection is not hand-picked: each scenario list (official test_split) is shuffled with seed 17 and the FIRST image that
has at least one error (FP or FN) is taken. Per-image TP/FP/FN uses the official CULane rule re-implemented here:
lanes drawn as 30-px wide polylines at 1640x590, IoU > 0.5, one-to-one matching (Hungarian).
Writes lane_failure_examples.png (3x3 grid: GT green, prediction red) + lane_failure_examples.json (chosen images, counts,
how many images were scanned before the first error).
"""
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from scipy.optimize import linear_sum_assignment

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CUL = Path("E:/Đồ án/data/canonical/CULane")
PRED = Path("E:/FA26AI71_Quan/artifacts/experiments/clrnet_confirm_seed17/finalization/test/14-db2824a8c380/predictions")
OUT = Path(__file__).resolve().parent
W, H, WIDTH, IOU = 1640, 590, 30, 0.5
SCEN = [("test0_normal", "normal"), ("test1_crowd", "crowd"), ("test8_night", "night"), ("test4_noline", "no line"),
        ("test3_shadow", "shadow"), ("test5_arrow", "arrow"), ("test2_hlight", "dazzle"), ("test6_curve", "curve"),
        ("test7_cross", "crossroad")]


def read_lanes(p):
    if not p.exists():
        return []
    out = []
    for line in p.read_text().split("\n"):
        v = [float(x) for x in line.split()]
        if len(v) >= 4:
            out.append(np.array(v).reshape(-1, 2))
    return out


def mask(lane):
    m = np.zeros((H, W), np.uint8)
    cv2.polylines(m, [np.round(lane).astype(np.int32)], False, 1, WIDTH)
    return m.astype(bool)


def match(gt, pr):
    if not gt or not pr:
        return 0, len(pr), len(gt)
    gm, pm = [mask(g) for g in gt], [mask(p) for p in pr]
    iou = np.array([[(a & b).sum() / max((a | b).sum(), 1) for b in pm] for a in gm])
    r, c = linear_sum_assignment(-iou)
    tp = int(sum(iou[i, j] > IOU for i, j in zip(r, c)))
    return tp, len(pr) - tp, len(gt) - tp


rng = np.random.default_rng(17)
picked = []
for fname, label in SCEN:
    names = [n.strip().lstrip("/") for n in (CUL / "list/test_split" / f"{fname}.txt").read_text().split("\n") if n.strip()]
    order = rng.permutation(len(names))
    for k, i in enumerate(order, 1):
        n = names[i]
        stem = n[:-4]
        gt = read_lanes(CUL / f"{stem}.lines.txt")
        pr = read_lanes(PRED / f"{stem}.lines.txt")
        tp, fp, fn = match(gt, pr)
        if fp + fn > 0:
            picked.append({"scenario": label, "image": n, "tp": tp, "fp": fp, "fn": fn, "scanned": k, "gt": gt, "pr": pr})
            break

fig, axes = plt.subplots(3, 3, figsize=(15, 6.6))
for ax, p in zip(axes.ravel(), picked):
    img = cv2.cvtColor(cv2.imdecode(np.fromfile(str(CUL / p["image"]), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    for lane in p["gt"]:
        cv2.polylines(img, [np.round(lane).astype(np.int32)], False, (40, 220, 60), 8)
    for lane in p["pr"]:
        cv2.polylines(img, [np.round(lane).astype(np.int32)], False, (235, 40, 40), 5)
    ax.imshow(cv2.resize(img, (820, 295), interpolation=cv2.INTER_AREA))
    ax.set_title(f"{p['scenario']}: TP {p['tp']}, FP {p['fp']}, FN {p['fn']}", fontsize=10)
    ax.axis("off")
fig.suptitle("CLRNet-R18 (seed 17) trên CULane test: mỗi scenario lấy ảnh lỗi đầu tiên sau khi xáo ngẫu nhiên (seed 17). "
             "Xanh = nhãn GT, đỏ = dự đoán", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "lane_failure_examples.png", dpi=110)
json.dump({"rule": "first image with FP+FN>0 after seeded shuffle (seed 17) per official scenario list; IoU>0.5, width 30 px",
           "cases": [{k: v for k, v in p.items() if k not in ("gt", "pr")} for p in picked]},
          open(OUT / "lane_failure_examples.json", "w", encoding="utf-8"), indent=1)
for p in picked:
    print(p["scenario"], p["image"], "TP/FP/FN", p["tp"], p["fp"], p["fn"], "scanned", p["scanned"])
