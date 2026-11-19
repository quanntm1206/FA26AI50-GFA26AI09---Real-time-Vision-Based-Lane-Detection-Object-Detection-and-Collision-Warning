import json, statistics, sys
from pathlib import Path
S = Path(sys.argv[1])
fr = json.load(open(S / "frames.json", encoding="utf-8"))
allowed = {"A": 0, "B": 0}; area = []; n_ign = []
for r in fr:
    for t in ("A", "B"):
        if t not in r.get("excluded_from_folds", []):
            allowed[t] += 1
    W, H = r["image_wh"]
    ig = json.load(open(S / "ignore" / (r["stem"] + ".json"), encoding="utf-8"))
    n_ign.append(len(ig))
    # union area approx via a coarse 64x36 grid
    cells = set()
    for x1, y1, x2, y2 in ig:
        for gx in range(int(x1 / W * 64), min(64, int(x2 / W * 64) + 1)):
            for gy in range(int(y1 / H * 36), min(36, int(y2 / H * 36) + 1)):
                cells.add((gx, gy))
    area.append(len(cells) / (64 * 36))
q = statistics.quantiles(area, n=20)
print("silver frames allowed for train fold A:", allowed["A"], " B:", allowed["B"], " total:", len(fr))
print("ignore boxes/frame median %.0f p95 %.0f" % (statistics.median(n_ign), statistics.quantiles(n_ign, n=20)[18]))
print("ignore area fraction (coarse, overestimates) median %.3f p75 %.3f p95 %.3f max %.3f" % (statistics.median(area), q[14], q[18], max(area)))
