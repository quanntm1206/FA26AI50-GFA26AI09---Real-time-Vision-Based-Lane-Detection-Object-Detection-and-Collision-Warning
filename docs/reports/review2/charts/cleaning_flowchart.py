"""Review 2 (object), section 1.2: data cleaning / labelling flowchart (charts as code).
Every number is a step count already reported in section 1.1-1.4 (sources: human_pack_v1/summary.json, folds.json,
anon_h_v2/summary.json, anon_s/summary.json, near_duplicates.json, rfs_info.json). Writes cleaning_flowchart.png + .json."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).resolve().parent
COLS = {  # column -> list of (box text, colour)
    "BDD100K (public)": [
        ("Pack v1: thiếu box pedestrian /\nmotorcycle / bicycle → LOẠI", "#f4cccc"),
        ("Pack v2: kiểm SHA-256, 0 ảnh rỗng\n69 863 train + 10 000 val, 10 lớp", "#d9ead3"),
        ("Kiểm gần trùng (dHash ≤ 4 bit)\nval ↔ train: 565 / 10 000 ảnh", "#fff2cc"),
        ("Cân bằng CHỈ trên train: RFS\nt = 0.2 → 78 904 dòng (+12.9 %)", "#cfe2f3"),
    ],
    "A73 + dashcam: tập eval": [
        ("Trích frame lưới 2 s: 8 367 frame\n(15 session A73 + 84 video)", "#d9ead3"),
        ("Tách theo thời gian / session TRƯỚC\neval 597 · pool 6 920 · embargo 850", "#cfe2f3"),
        ("5 detector đề xuất box → 6 493 cụm\n(IoU 0.5)", "#fff2cc"),
        ("Người duyệt verdict: 4 802 đúng · 415 sai\nlớp · 1 045 FP · 231 trùng", "#fff2cc"),
        ("Vật bị sót: +229 box; gộp trùng 341 nhóm\n→ tối đa 1 TP / vật", "#fff2cc"),
        ("Duyệt mù box unjudged: +123 / +167 (GT2)\nduyệt 25/10: +125 / +143 (GT3)", "#fff2cc"),
        ("2 fold theo 23 nhóm session\nfold A 298 · fold B 299 frame", "#d9ead3"),
    ],
    "A73: pool silver + riêng tư": [
        ("Loại ±60 s quanh eval/embargo (626)\nloại session kề fold test (4 280)", "#f4cccc"),
        ("Bỏ 856 frame gần embargo", "#f4cccc"),
        ("Silver: teacher D1 + ft960 (WBF), ngưỡng\ntheo lớp, conf thấp → ignore-mask", "#fff2cc"),
        ("6 064 frame, 45 777 nhãn silver\n(chỉ dùng để train)", "#d9ead3"),
        ("EgoBlur: 4 301 mặt + 13 110 biển số\naudit 50 frame + 24 vùng: PASS", "#ead1dc"),
        ("Kiểm gần trùng eval ↔ silver\n44 / 597 frame (dHash ≤ 4 bit)", "#fff2cc"),
    ],
}
W, H, GAP = 3.3, 0.62, 0.32
fig, ax = plt.subplots(figsize=(13, 8.4))
for c, (title, boxes) in enumerate(COLS.items()):
    x = c * 4.3
    ax.text(x + W / 2, 0.55, title, ha="center", va="center", fontsize=11, weight="bold")
    for i, (txt, col) in enumerate(boxes):
        y = -i * (H + GAP)
        ax.add_patch(FancyBboxPatch((x, y - H), W, H, boxstyle="round,pad=0.03", fc=col, ec="#444", lw=0.8))
        ax.text(x + W / 2, y - H / 2, txt, ha="center", va="center", fontsize=8.6)
        if i:
            ax.add_patch(FancyArrowPatch((x + W / 2, y + GAP), (x + W / 2, y + 0.02), arrowstyle="-|>",
                                         mutation_scale=10, color="#444"))
# pool split feeds the silver column
y_split = -1 * (H + GAP) - H / 2
ax.add_patch(FancyArrowPatch((4.3 + W, y_split), (8.6, -H / 2), arrowstyle="-|>", mutation_scale=10, color="#444",
                             connectionstyle="arc3,rad=-0.25"))
ax.text(7.75, -0.25, "pool", fontsize=8, style="italic")
legend = [("#d9ead3", "dữ liệu giữ lại"), ("#f4cccc", "loại bỏ"), ("#fff2cc", "kiểm / gán nhãn"),
          ("#cfe2f3", "chia tập / cân bằng"), ("#ead1dc", "riêng tư")]
for k, (col, lab) in enumerate(legend):
    ax.add_patch(FancyBboxPatch((k * 2.6, -7.05), 0.3, 0.22, boxstyle="round,pad=0.02", fc=col, ec="#444", lw=0.6))
    ax.text(k * 2.6 + 0.4, -6.94, lab, va="center", fontsize=8.5)
ax.set_xlim(-0.2, 12.3); ax.set_ylim(-7.2, 0.85); ax.axis("off")
fig.suptitle("Quy trình làm sạch và gán nhãn (val / fold test giữ phân bố gốc; cân bằng chỉ trên train)", fontsize=12)
fig.tight_layout(); fig.savefig(HERE / "cleaning_flowchart.png", dpi=150); plt.close(fig)
(HERE / "cleaning_flowchart.json").write_text(json.dumps({"note": __doc__, "columns": {k: [t for t, _ in v] for k, v in COLS.items()}},
                                                          indent=1, ensure_ascii=False), encoding="utf-8")
print("written", HERE / "cleaning_flowchart.png")
