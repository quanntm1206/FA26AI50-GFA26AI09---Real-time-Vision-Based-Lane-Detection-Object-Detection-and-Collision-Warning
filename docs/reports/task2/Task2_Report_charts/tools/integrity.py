"""Checklist 1.5.2: integrity of the processed datasets used in Task 2 (read-only)."""
import json, os, sys, hashlib, time
R = "E:/Đồ án/data/canonical"
out = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "checks": {}}
cul = R + "/CULane"
for split, lst in (("train", "list/train_gt.txt"), ("val", "list/val_gt.txt"), ("test", "list/test.txt")):
    p = os.path.join(cul, lst)
    lines = [l.split()[0] for l in open(p) if l.strip()]
    miss_img = miss_lbl = 0
    for rel in lines:
        img = cul + rel
        if not os.path.exists(img): miss_img += 1
        if not os.path.exists(img[:-4] + ".lines.txt"): miss_lbl += 1
    out["checks"][f"CULane_{split}"] = {"list": lst, "records": len(lines), "missing_images": miss_img, "missing_labels": miss_lbl,
                                       "list_sha256": hashlib.sha256(open(p, "rb").read()).hexdigest()}
    print(split, out["checks"][f"CULane_{split}"], flush=True)
kt = R + "/KITTI/Tracking/training"
seqs = sorted(os.listdir(kt + "/image_02"))
bad = []
n = 0
for s in seqs:
    fr = sorted(os.listdir(f"{kt}/image_02/{s}")); n += len(fr)
    if [int(f[:6]) for f in fr] != list(range(len(fr))): bad.append(s)
    if not os.path.exists(f"{kt}/label_02/{s}.txt") or not os.path.exists(f"{kt}/calib/{s}.txt"): bad.append(s + ":label/calib")
out["checks"]["KITTI_Tracking"] = {"sequences": len(seqs), "frames": n, "problems": bad}
print(out["checks"]["KITTI_Tracking"])
json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), indent=1)
