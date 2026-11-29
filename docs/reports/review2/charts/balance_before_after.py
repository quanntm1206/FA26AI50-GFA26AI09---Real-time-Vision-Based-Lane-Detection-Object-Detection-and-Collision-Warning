"""Task B3 (blocker F016): class box counts BEFORE vs AFTER imbalance handling, counted from the actual train lists.
  BDD train (69 863 imgs)  ->  BDD RFS list (78 904 lines)  ->  D4 run train list (RFS + human x10 + silver x2)
Writes taskC/balance_before_after.json + chart balance_before_after.png (log scale). Run in WSL venv."""
import collections, json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

W = Path.home() / "adas_object_work/datasets"
NAMES = ["pedestrian", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle", "traffic light", "traffic sign"]
RUN = Path(sys.argv[1] if len(sys.argv) > 1 else "/mnt/d/FA26AI71_d4/runs_foldA/d4_foldA_s17_maskon")
OUT = Path("/mnt/d/FA26AI71_d4/taskC")


def label_of(img: str) -> Path:
    p = Path(img.strip())
    parts = list(p.parts)
    i = len(parts) - 1 - parts[::-1].index("images")
    parts[i] = "labels"
    lp = Path(*parts).with_suffix(".txt")
    if not lp.exists() and "d4_pack_v1" in str(lp):   # the fold-A runs listed pack v1; v2 has the same labels on F:
        lp = Path(str(lp).replace("d4_pack_v1", "d4_pack_v2"))
    return lp


def count(lines):
    c, missing, cache = collections.Counter(), 0, {}
    for ln in lines:
        if not ln.strip():
            continue
        if ln not in cache:
            lp = label_of(ln); cc = collections.Counter()
            if lp.exists():
                for row in lp.read_text().splitlines():
                    if row.strip():
                        cc[int(row.split()[0])] += 1
            else:
                missing += 1
            cache[ln] = cc
        c.update(cache[ln])
    return {NAMES[k]: v for k, v in sorted(c.items())}, missing


bdd_train = [str(p) for p in sorted((W / "bdd100k_det_yolo/images/train").glob("*.jpg"))]
rfs = (W / "bdd100k_det_rfs/train_rfs.txt").read_text().splitlines()
run = (RUN / "train_list.txt").read_text().splitlines()
res = {}
for name, lines in (("bdd_train", bdd_train), ("bdd_rfs", rfs), ("d4_run_" + RUN.name, run)):
    cnt, miss = count(lines)
    res[name] = {"lines": len([l for l in lines if l.strip()]), "boxes": cnt, "missing_label_files": miss}
    print(name, res[name]["lines"], "missing", miss, cnt)
(OUT / "balance_before_after.json").write_text(json.dumps(res, indent=1))

keys = list(res)
fig, ax = plt.subplots(figsize=(10, 4.2))
w = 0.27
for i, k in enumerate(keys):
    tot = sum(res[k]["boxes"].values())
    ax.bar([x + (i - 1) * w for x in range(len(NAMES))], [res[k]["boxes"].get(n, 0) / tot * 100 for n in NAMES], w,
           label=f"{k} ({res[k]['lines']:,} dòng)")
ax.set_yscale("log"); ax.set_ylabel("% số box (thang log)"); ax.set_xticks(range(len(NAMES))); ax.set_xticklabels(NAMES, rotation=25)
ax.set_title("Phân bố lớp trước / sau xử lý mất cân bằng (đếm từ danh sách train thật)"); ax.legend(fontsize=8); ax.grid(axis="y", alpha=.3)
fig.tight_layout(); fig.savefig(OUT / "balance_before_after.png", dpi=150)
print("wrote", OUT / "balance_before_after.png")
