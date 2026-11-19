"""Lane marking-type imbalance, before/after oversampling (train only) + 3-seed ablation on calibration.
Source: imbalance_ablation_v1.json (class_counts = training strips, per_seed metrics on calibration 1,077 frames).
'After' = expected class share drawn by the 1/frequency sampler (each non-empty class equally likely), not a count.
Writes lane_imbalance_before_after.png/.json."""
import json
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SRC = ("E:/FA26AI71_Quan/artifacts/lane/intrusion_next/dz_rv3_h3_bdd_20261003/imbalance_ablation_v1/"
       "imbalance_ablation_v1.json")
OUT = Path(__file__).resolve().parent
d = json.load(open(SRC))
names = ["liền-đơn", "liền-đôi", "đứt-đơn", "đứt-đôi", "hỗn hợp"]
cnt = d["results"]["C16_oversampled"]["class_counts"]
tot = sum(cnt)
nz = [c for c in cnt if c > 0]
before = [c / tot * 100 for c in cnt]
after = [(100 / len(nz) if c > 0 else 0) for c in cnt]
res = {}
for k, lab in (("C16_oversampled", "có oversampling (C16)"), ("C16U_uniform", "lấy mẫu tự nhiên (C16U)")):
    ps = d["results"][k]["per_seed"]
    res[lab] = {m: [p[m] for p in ps] for m in ("coverage", "type_accuracy", "macro_recall_type")}

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
x = range(len(names))
ax[0].bar([i - 0.2 for i in x], before, 0.4, label=f"trước: phân bố tự nhiên ({tot:,} strip train)", color="#7f8c8d")
ax[0].bar([i + 0.2 for i in x], after, 0.4, label="sau: tỉ lệ rút kỳ vọng của sampler 1/tần suất", color="#e08a2e")
for i, (b, c) in enumerate(zip(before, cnt)):
    ax[0].text(i - 0.2, b + 1, f"{c:,}", ha="center", fontsize=7)
ax[0].set_xticks(list(x), names)
ax[0].set_ylabel("% mẫu train")
ax[0].set_ylim(0, 60)
ax[0].set_title("Loại vạch: phân bố lớp trên TRAIN (calibration/test giữ nguyên)", fontsize=9)
ax[0].legend(fontsize=7)
ms = [("coverage", "coverage"), ("type_accuracy", "độ đúng loại vạch"), ("macro_recall_type", "macro recall")]
cols = {"có oversampling (C16)": "#e08a2e", "lấy mẫu tự nhiên (C16U)": "#3b7dd8"}
for j, (lab, v) in enumerate(res.items()):
    for i, (m, _) in enumerate(ms):
        xs = i + (j - 0.5) * 0.35
        ax[1].scatter([xs] * 3, v[m], color=cols[lab], s=18, zorder=3)
        mu, sd = st.mean(v[m]), st.stdev(v[m])
        ax[1].errorbar(xs, mu, yerr=sd, fmt="_", color="black", capsize=4)
        ax[1].text(xs, mu + sd + 0.003, f"{mu:.3f}±{sd:.3f}", ha="center", fontsize=7)
    ax[1].scatter([], [], color=cols[lab], label=lab)
ax[1].set_xticks(range(3), [n for _, n in ms])
ax[1].set_ylim(0.9, 1.01)
ax[1].set_title("Ablation 3 seed trên calibration (1.077 frame): điểm = từng seed, vạch = mean ± std", fontsize=9)
ax[1].legend(fontsize=7, loc="lower right")
ax[1].grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "lane_imbalance_before_after.png", dpi=150)
json.dump({"class_names": names, "class_counts_train": cnt, "before_pct": before, "after_expected_pct": after,
           "per_seed": res}, open(OUT / "lane_imbalance_before_after.json", "w", encoding="utf-8"), ensure_ascii=False,
          indent=1)
print("ok")
