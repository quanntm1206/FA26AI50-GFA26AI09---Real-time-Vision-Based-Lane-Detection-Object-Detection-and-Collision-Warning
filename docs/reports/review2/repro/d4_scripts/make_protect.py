"""protect.json for a73_anonymize --protect: traffic sign / traffic light label boxes that do not intersect any person or
vehicle label box (a plate/face can only be on a person or vehicle). Input: YOLO label dir + frames (frame_file -> image_wh).
  human: python make_protect.py human <human_pack_v1> <out.json>
  silver: python make_protect.py silver <S3 dir> <out.json>
"""
import json, sys
from pathlib import Path

BDD = ["pedestrian", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle", "traffic light", "traffic sign"]
SIGN = {"traffic light", "traffic sign"}
mode, root, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
if mode == "human":
    fr = json.load(open(root / "frames.json", encoding="utf-8"))["frames"]
    items = [(ff, root / "labels" / (ff.replace("/", "__") + ".txt"), v["image_wh"]) for ff, v in fr.items()]
else:
    fr = json.load(open(root / "frames.json", encoding="utf-8"))
    items = [(r["frame_file"], root / "labels" / (r["stem"] + ".txt"), r["image_wh"]) for r in fr]
res, n_sign, n_prot = {}, 0, 0
for ff, lp, (W, H) in items:
    boxes = []
    for line in lp.read_text().split("\n") if lp.exists() else []:
        if line.strip():
            c, cx, cy, w, h = line.split(); cx, cy, w, h = float(cx) * W, float(cy) * H, float(w) * W, float(h) * H
            boxes.append((BDD[int(c)], [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]))
    others = [b for c, b in boxes if c not in SIGN]
    inter = lambda a, b: min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])
    keep = []
    for c, b in boxes:
        if c in SIGN:
            n_sign += 1
            if not any(inter(b, o) for o in others):
                keep.append([round(v, 1) for v in b])
    if keep:
        res[ff] = keep; n_prot += len(keep)
out.write_text(json.dumps(res), encoding="utf-8")
print(f"frames {len(items)}  sign/light boxes {n_sign}  protected {n_prot}  frames with protect {len(res)}")
