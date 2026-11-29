"""E2: detection recall vs ground-truth distance, D1 vs D4/D4.1 (conf >= 0.25, imgsz 960, half).
KITTI Tracking training (all sequences, every 3rd frame): GT 3D location z (camera) per object; Car/Van/Truck = vehicle,
Pedestrian/Cyclist = vru; truncated <= 1, occluded <= 1 (same eligibility as the 2026-10-13 KITTI range eval).
Detected = any road-user prediction with IoU >= 0.5 (class-agnostic); strict = same coarse group.
CARLA capture_v4 (lead car, gt_gap_m): detected = a vehicle box near the image centre whose height matches the expected
lead height within x0.6..x1.6 (approximate: no per-frame GT box).
Bootstrap: resample KITTI sequences / CARLA episodes (2000, seed 17) for D4x - D1 recall per bin."""
import json, random, sys
from collections import defaultdict
from pathlib import Path

from ultralytics import YOLO

K = Path("/mnt/e/Đồ án/data/canonical/KITTI/Tracking/training")
C = Path("/mnt/c/safegap_carla/capture_v4")
OUT = Path("/mnt/d/FA26AI71_d4/e2_range"); OUT.mkdir(parents=True, exist_ok=True)
MODELS = {"D1": "/mnt/d/FA26AI71_d4/d1_rfs_best.pt",
          "D4_s17": "/mnt/d/FA26AI71_d4/runs_foldA/d4_foldA_s17_maskon/weights/best.pt",
          "D41_s17": "/mnt/d/FA26AI71_d4/runs_foldA_d41/d41_foldA_s17_maskon/weights/best.pt",
          "D41_s29": "/mnt/d/FA26AI71_d4/runs_foldA_d41/d41_foldA_s29_maskon/weights/best.pt",
          "D41_s43": "/mnt/d/FA26AI71_d4/runs_foldA_d41/d41_foldA_s43_maskon/weights/best.pt"}
VEH = {"car", "truck", "bus", "train"}; VRU = {"pedestrian", "rider", "bicycle", "motorcycle"}
KBINS = [0, 10, 20, 30, 40, 50, 60, 70, 80, 100, 150]
CBINS = [0, 20, 40, 60, 80, 100, 130, 160, 220]


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def bin_of(d, bins):
    for lo, hi in zip(bins, bins[1:]):
        if lo <= d < hi:
            return f"{lo}-{hi}"
    return None


def kitti_items():
    items = []
    for lab in sorted((K / "label_02").glob("*.txt")):
        seq = lab.stem; per = defaultdict(list)
        for line in lab.read_text().splitlines():
            f = line.split()
            typ = f[2]
            if typ not in ("Car", "Van", "Truck", "Pedestrian", "Cyclist"):
                continue
            if int(f[3]) > 1 or int(f[4]) > 1:
                continue
            fr = int(f[0]); box = list(map(float, f[6:10])); z = float(f[15])
            per[fr].append(("vehicle" if typ in ("Car", "Van", "Truck") else "vru", box, z))
        for fr in sorted(per)[::3]:
            img = K / "image_02" / seq / f"{fr:06d}.png"
            if img.exists():
                items.append((seq, str(img), per[fr]))
    return items


def carla_items():
    rows = [json.loads(l) for l in open(C / "frames.jsonl")]
    return [(r["episode"], str(C / r["frame_file"]), r["gt_gap_m"]) for r in rows[::2] if r["gt_gap_m"] and r["gt_gap_m"] > 2]


def boot(per_group, groups, seed=17, n=2000):
    """per_group[g] = (hits_d1, hits_dx, n) -> CI of recall diff over resampled groups."""
    rng = random.Random(seed); diffs = []
    for _ in range(n):
        h1 = hx = t = 0
        for g in (rng.choice(groups) for _ in groups):
            a, b, c = per_group.get(g, (0, 0, 0)); h1 += a; hx += b; t += c
        if t:
            diffs.append((hx - h1) / t)
    diffs.sort()
    return [round(diffs[int(0.025 * len(diffs))], 4), round(diffs[int(0.975 * len(diffs)) - 1], 4)] if diffs else None


def main():
    kit = kitti_items(); car = carla_items()
    print("kitti frames", len(kit), "carla frames", len(car), flush=True)
    hits = {m: {} for m in MODELS}   # model -> key -> 1/0 ; key = (dataset, group, idx)
    meta = {}
    for name, w in MODELS.items():
        model = YOLO(w)
        for ds, items in (("kitti", kit), ("carla", car)):
            for i in range(0, len(items), 32):
                chunk = items[i:i + 32]
                res = model.predict([c[1] for c in chunk], imgsz=960, conf=0.25, half=True, verbose=False)
                for j, (it, r) in enumerate(zip(chunk, res)):
                    names = r.names
                    preds = [(names[int(c)], b.tolist()) for c, b in zip(r.boxes.cls, r.boxes.xyxy)]
                    if ds == "kitti":
                        seq, _p, objs = it; used = set()
                        for k, (grp, box, z) in enumerate(sorted(it[2], key=lambda o: o[2])):
                            best, bi = 0.5, None
                            for q, (lab, pb) in enumerate(preds):
                                if q in used or (lab not in VEH and lab not in VRU):
                                    continue
                                v = iou(box, pb)
                                if v >= best:
                                    best, bi = v, q
                            key = ("kitti", seq, i + j, k)
                            strict = bi is not None and ((preds[bi][0] in VEH) == (grp == "vehicle"))
                            if bi is not None:
                                used.add(bi)
                            hits[name][key] = (bi is not None, strict)
                            meta[key] = (grp, z)
                    else:
                        ep, _p, gap = it; d = gap + 2.4; h_exp = 640.0 * 1.49 / d; W = r.orig_shape[1]
                        ok = any(lab in VEH and 0.6 * h_exp <= pb[3] - pb[1] <= 1.6 * h_exp
                                 and abs((pb[0] + pb[2]) / 2 - W / 2) <= max(80.0, 2 * (pb[2] - pb[0])) for lab, pb in preds)
                        key = ("carla", ep, i + j, 0); hits[name][key] = (ok, ok); meta[key] = ("lead_car", gap)
        print("done", name, flush=True)
    out = {"note": __doc__, "models": list(MODELS), "tables": {}}
    for ds, bins in (("kitti", KBINS), ("carla", CBINS)):
        for grp in (("vehicle", "vru") if ds == "kitti" else ("lead_car",)):
            keys = [k for k in meta if k[0] == ds and meta[k][0] == grp]
            tab = {}
            for b in [f"{lo}-{hi}" for lo, hi in zip(bins, bins[1:])]:
                kb = [k for k in keys if bin_of(meta[k][1], bins) == b]
                if not kb:
                    continue
                row = {"n": len(kb)}
                for m in MODELS:
                    row[m] = round(sum(hits[m][k][0] for k in kb) / len(kb), 4)
                    row[m + "_strict"] = round(sum(hits[m][k][1] for k in kb) / len(kb), 4)
                groups = sorted({k[1] for k in kb})
                for m in MODELS:
                    if m == "D1":
                        continue
                    pg = defaultdict(lambda: [0, 0, 0])
                    for k in kb:
                        g = pg[k[1]]; g[0] += hits["D1"][k][0]; g[1] += hits[m][k][0]; g[2] += 1
                    row[m + "_minus_D1_ci95"] = boot({g: tuple(v) for g, v in pg.items()}, groups)
                tab[b] = row
            out["tables"][f"{ds}:{grp}"] = tab
    (OUT / "e2_range_recall_v1.json").write_text(json.dumps(out, indent=1))
    for t, tab in out["tables"].items():
        print("==", t)
        for b, row in tab.items():
            print(f"  {b:>8} n={row['n']:5d} " + " ".join(f"{m}={row[m]:.3f}" for m in MODELS)
                  + "  D41s17-D1 CI " + str(row.get("D41_s17_minus_D1_ci95")))


if __name__ == "__main__":
    main()
