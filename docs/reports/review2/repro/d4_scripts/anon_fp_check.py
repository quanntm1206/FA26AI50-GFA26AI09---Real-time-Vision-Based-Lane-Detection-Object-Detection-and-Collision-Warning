"""Where do the blur boxes fall relative to the human labels? Uses box centre containment in label boxes."""
import json, sys
from collections import Counter
from pathlib import Path

H = Path(sys.argv[1]); OUT = Path(sys.argv[2])
BDD = ["pedestrian", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle", "traffic light", "traffic sign"]
frames = json.load(open(H / "frames.json", encoding="utf-8"))["frames"]
lab_files = {p.stem: p for p in (H / "labels").rglob("*.txt")}
def labels(ff, wh):
    stem = ff.replace("/", "__")
    p = lab_files.get(stem)
    if p is None:
        return None
    W, Hh = wh; out = []
    for line in p.read_text().split("\n"):
        if line.strip():
            c, cx, cy, w, h = line.split(); cx, cy, w, h = float(cx) * W, float(cy) * Hh, float(w) * W, float(h) * Hh
            out.append((BDD[int(c)], cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
    return out
cat = Counter(); miss = 0; by = Counter()
for l in open(OUT / "manifest.jsonl", encoding="utf-8"):
    r = json.loads(l); L = labels(r["frame_file"], frames[r["frame_file"]]["image_wh"])
    if L is None:
        miss += 1; continue
    for b in r["boxes"]:
        x, y = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        hit = [c for c, x1, y1, x2, y2 in L if x1 <= x <= x2 and y1 <= y <= y2]
        k = "person" if {"pedestrian", "rider"} & set(hit) else "vehicle" if {"car", "truck", "bus", "motorcycle", "bicycle", "train"} & set(hit) else "sign/light" if hit else "none"
        cat[(b[5], b[6], k)] += 1
        by[(b[5], b[6], k, "hi" if b[4] >= 0.6 else "lo")] += 1
print("frames without label file:", miss)
for k in sorted(cat): print(k, cat[k])
print("--- by score (>=0.6 hi)")
for k in sorted(by): print(k, by[k])

