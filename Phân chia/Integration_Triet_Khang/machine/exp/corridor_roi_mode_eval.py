"""Usage: python corridor_roi_mode_eval.py <kitti_corridor.json> <yolov8s best.pt> <out.json> <KITTI/Tracking/training>
ROI-mode experiment (KITTI tracking dev 0000-0010, every 2nd frame): detector yolov8s (tracking protocol v2, conf 0.25,
half) on (a) full frame @960, (b) corridor crop @960, (c) corridor crop @640. Class-agnostic recall at IoU>=0.5 of KITTI GT
(Car/Van/Truck/Pedestrian/Person_sitting/Cyclist, not DontCare), split by corridor bin of the GT ground contact
(band = ego + adjacent + watch = centre +- 2.5 lane widths, x <= 80 m) and VRU; plus detector wall ms per frame."""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "src"))
from adas_baselines.lane.intrusion import CameraProfile, LaneIntrusionError, project_image_points_to_ground  # noqa: E402
from ultralytics import YOLO  # noqa: E402

K = Path(sys.argv[4])  # KITTI tracking training dir
COR = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
WEIGHTS = sys.argv[2]
OUT = Path(sys.argv[3])
KEEP = {"Car", "Van", "Truck", "Pedestrian", "Person_sitting", "Cyclist"}
VRU = {"Pedestrian", "Person_sitting", "Cyclist"}
model = YOLO(WEIGHTS)


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def detect(img, imgsz, off=(0, 0)):
    t0 = time.perf_counter()
    r = model.predict(img, imgsz=imgsz, conf=0.25, half=True, device=0, verbose=False)[0]
    ms = (time.perf_counter() - t0) * 1000
    boxes = r.boxes.xyxy.cpu().numpy() if r.boxes is not None and len(r.boxes) else np.zeros((0, 4))
    boxes[:, [0, 2]] += off[0]; boxes[:, [1, 3]] += off[1]
    return boxes, ms


modes = {"full_960": None, "crop_960": 960, "crop_640": 640}
stats = {m: {"ms": [], "hit": {}, "n": {}} for m in modes}
dummy = np.zeros((375, 1242, 3), np.uint8)
for _ in range(10):
    model.predict(dummy, imgsz=960, half=True, device=0, verbose=False)
    model.predict(dummy[:300, :900], imgsz=640, half=True, device=0, verbose=False)
crop_area = []
for seq, info in COR.items():
    prof = CameraProfile(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in info["profile"].items()})
    gt = {}
    for line in (K / "label_02" / f"{seq}.txt").read_text().splitlines():
        f = line.split()
        if f[2] in KEEP:
            gt.setdefault(int(f[0]), []).append((f[2], [float(v) for v in f[6:10]]))
    paths = sorted((K / "image_02" / seq).glob("*.png"))
    for i in range(0, len(paths), 2):
        fr = info["frames"][str(i)]
        c = fr["corridor"]; coeffs = c["centerline_coeffs"]; wl = c["width_m"]
        x0, y0, x1, y1 = fr["crop_xyxy"]
        crop_area.append((x1 - x0) * (y1 - y0) / (info["image_wh"][0] * info["image_wh"][1]))
        img = cv2.imread(str(paths[i]))
        dets = {"full_960": detect(img, 960)}
        crop = np.ascontiguousarray(img[y0:y1, x0:x1])
        dets["crop_960"] = detect(crop, 960, (x0, y0))
        dets["crop_640"] = detect(crop, 640, (x0, y0))
        for cls, b in gt.get(i, []):
            try:
                gx, gy, _ = project_image_points_to_ground((((b[0] + b[2]) / 2, b[3]),), prof)[0]
                dy = gy - (coeffs[0] + coeffs[1] * gx + coeffs[2] * gx * gx)
                band = "in_band" if (abs(dy) <= 2.5 * wl and gx <= 80) else "outside_band"
            except LaneIntrusionError:
                band = "no_ground"
            keys = ["all", band, "vru_" + band if cls in VRU else "veh_" + band]
            if b[3] - b[1] >= 25:
                keys.append(band + "_h25")
            for m in modes:
                hit = any(iou(b, d) >= 0.5 for d in dets[m][0])
                for k in keys:
                    stats[m]["n"][k] = stats[m]["n"].get(k, 0) + 1
                    stats[m]["hit"][k] = stats[m]["hit"].get(k, 0) + int(hit)
        for m in modes:
            stats[m]["ms"].append(dets[m][1])
    print(seq, "done", flush=True)
rep = {"schema": "corridor-roi-mode-eval-v1", "data": "KITTI tracking training 0000-0010 (dev split), every 2nd frame",
       "detector": WEIGHTS, "crop_area_frac_mean": round(float(np.mean(crop_area)), 3), "modes": {}}
for m in modes:
    s = stats[m]
    rep["modes"][m] = {"det_ms_p50": round(float(np.percentile(s["ms"], 50)), 2), "det_ms_p95": round(float(np.percentile(s["ms"], 95)), 2),
                       "recall": {k: {"n": s["n"][k], "recall": round(s["hit"][k] / s["n"][k], 4)} for k in sorted(s["n"])}}
OUT.write_text(json.dumps(rep, indent=2), encoding="utf-8")
print(json.dumps(rep, indent=1))
