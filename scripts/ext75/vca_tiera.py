"""amendment 75 tier A: Vehicle-CV-ADAS (jason-li-831202, GPL-3.0, commit d292461) forward collision warning, re-implemented (nothing imported).

Cited as VCA:<file>:<line> (source read only at F:/ext75/Vehicle-CV-ADAS):
  objects  demo.py:24-28 object_config = YOLOv10n COCO, box_score 0.4 (yolov10 is NMS-free) -> Ultralytics yolov10n.pt, conf 0.4; labels from
           ObjectDetector/models/coco_label.txt (COCO 'motorcycle' is 'motorbike' there)
  lanes    demo.py:18-21 UFLDv2 CULane res18 (weights not shipped) -> UFLD v1 CULane 288x800 ONNX (the v1 path the repo also supports,
           TrafficLaneDetector/ufldDetector/ultrafastLaneDetector.py; model from self-driving-ish / PINTO zoo, disclosed);
           preprocessing RGB, resize to 800x288, ImageNet mean / std (lines 80-89); decode (lines 91-121): flip rows, softmax over the first
           griding_num (200) cells, expected location, argmax == griding_num -> no point, a lane needs > 2 points, x = loc * col_sample_w *
           1640 / 800 - 1, y = 590 * row_anchor[17 - i] / 288 - 1, scaled to the frame; core.py: area only when lanes 1 and 2 (the two middle
           of 4) are detected (__update_lanes_status), polygon = lane 1 + reversed lane 2 after the quadratic adjustment (__adjust_lanes_points,
           DetectFrame adjust_lanes=True)
  distance ObjectDetector/distanceMeasure.py:59-74: for labels person / bicycle / car / motorbike / bus / truck with ymax <= 650 px:
           d = RefH_inch * f / h_px / 12 * 0.3048 with f = 100 (not calibrated); calcCollisionPoint (lines 76-90): nearest point (x centre, ymax)
           inside the lane polygon
  warning  taskConditions.py:283-310 UpdateCollisionStatus: median of the last 5 collision distances (LimitedList 5, cleared when there is
           none); <= 1.5 -> WARNING, <= 3.0 -> PROMPT, else NORMAL
Frames are resized to 1280 px wide before everything (the ymax <= 650 filter assumes ~720p demo frames; disclosed). Output rows follow the
tracks.csv schema: one lead row per frame with a collision point, level 2 = WARNING, 1 = PROMPT, range_m = the VCA distance.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

INCH = 0.39
REF_H = {"person": 160 * INCH, "bicycle": 98 * INCH, "car": 150 * INCH, "motorbike": 100 * INCH, "bus": 319 * INCH, "truck": 346 * INCH}
F_PX = 100.0
YMAX = 650
WARN_D, MED_N = 1.5, 5
GRID, ROWS = 200, 18
ROW_ANCHOR = [round(v) for v in np.linspace(121, 287, ROWS)]
CU_W, CU_H = 1640, 590
IN_W, IN_H = 800, 288
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
FRAME_W = 1280
COCO_TO_VCA = {"person": "person", "bicycle": "bicycle", "car": "car", "motorcycle": "motorbike", "bus": "bus", "truck": "truck"}


def vca_distance(label: str, ymin: float, ymax: float) -> float | None:
    if label not in REF_H or ymax > YMAX or ymax - ymin <= 0:
        return None
    return REF_H[label] * F_PX / (ymax - ymin) / 12 * 0.3048


def ufld_lanes(out: np.ndarray, frame_w: int, frame_h: int) -> list[list[tuple[int, int]]]:
    """VCA ultrafastLaneDetector.__process_output for CULane; out = [201, 18, 4]."""
    o = out[:, ::-1, :]
    e = np.exp(o[:-1] - o[:-1].max(0, keepdims=True))
    prob = e / e.sum(0, keepdims=True)
    loc = (prob * (np.arange(GRID) + 1).reshape(-1, 1, 1)).sum(0)
    loc[np.argmax(o, 0) == GRID] = 0
    col_w = (IN_W - 1) / (GRID - 1)
    wr, hr = frame_w / CU_W, frame_h / CU_H
    lanes = []
    for k in range(loc.shape[1]):
        pts = []
        if np.sum(loc[:, k] != 0) > 2:
            for i in range(loc.shape[0]):
                if loc[i, k] > 0:
                    x = loc[i, k] * col_w * CU_W / IN_W - 1
                    y = CU_H * (ROW_ANCHOR[ROWS - 1 - i] / IN_H) - 1
                    pts.append((int(x * wr), int(y * hr)))
        lanes.append(pts)
    return lanes


def adjust(left: list, right: list, img_h: int) -> tuple[list, list]:
    """core.py __adjust_lanes_points (quadratic fit of both lanes when each has > 10 points)."""
    if len(left) == 0 or len(right) == 0:
        return left, right
    lx, ly = zip(*left)
    rx, ry = zip(*right)
    if len(ly) <= 10 or len(ry) <= 10:
        return left, right
    lf, rf = np.polyfit(ly, lx, 2), np.polyfit(ry, rx, 2)
    maxy, miny = max(img_h - 1, max(ly), max(ry)), min(img_h // 3, min(ly), min(ry))
    ys = np.linspace(miny, maxy, img_h)
    lfx, rfx = np.polyval(lf, ys), np.polyval(rf, ys)
    return ([(int(a), int(y)) for a, y in zip(lfx, ys) if y >= min(ly) and a >= 0],
            [(int(a), int(y)) for a, y in zip(rfx, ys) if y >= min(ry) and a >= 0])


def lane_area(lanes: list, img_h: int) -> np.ndarray | None:
    if len(lanes) != 4 or not (lanes[1] and lanes[2]):
        return None
    left, right = adjust(lanes[1], lanes[2], img_h)
    if not left or not right:
        return None
    return np.vstack((np.array(left), np.flipud(np.array(right)))).astype(np.int32)


def collision_point(dets: list[dict], poly: np.ndarray | None) -> dict | None:
    if poly is None or len(poly) < 3:
        return None
    for d in sorted((d for d in dets if d["dist"] is not None), key=lambda d: d["dist"]):
        if cv2.pointPolygonTest(poly.reshape(-1, 1, 2), (float(d["xc"]), float(d["ymax"])), False) >= 0:
            return d
    return None


class CollisionState:
    """taskConditions.UpdateCollisionStatus: 0 NORMAL / UNKNOWN, 1 PROMPT, 2 WARNING."""

    def __init__(self):
        self.rec: list[float] = []
        self.level = 0

    def update(self, dist: float | None) -> int:
        if dist is None:
            self.rec.clear()
            self.level = 0
            return 0
        self.rec = (self.rec + [dist])[-MED_N:]
        if len(self.rec) == MED_N:
            m = float(np.median(self.rec))
            self.level = 2 if m <= WARN_D else 1 if m <= 2 * WARN_D else 0
        return self.level


class VcaSystem:
    def __init__(self, det_weights: str, lane_onnx: str):
        import onnxruntime as ort
        from ultralytics import YOLO
        self.det = YOLO(det_weights)
        self.lane = ort.InferenceSession(lane_onnx, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        self.state = CollisionState()

    def reset(self) -> None:
        self.state = CollisionState()

    def step(self, frame_bgr: np.ndarray) -> tuple[int, dict | None, float]:
        """(level, collision detection in ORIGINAL frame pixels, scale)."""
        s = FRAME_W / frame_bgr.shape[1]
        img = cv2.resize(frame_bgr, (FRAME_W, int(round(frame_bgr.shape[0] * s))))
        h, w = img.shape[:2]
        r = self.det.predict(img, conf=0.4, verbose=False)[0]
        dets = []
        for b, c, k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()):
            lab = COCO_TO_VCA.get(self.det.names[int(k)])
            if lab is None:
                continue
            x1, y1, x2, y2 = (float(v) for v in b)
            dets.append({"label": lab, "conf": float(c), "box": (x1, y1, x2, y2), "xc": (x1 + x2) // 2, "ymax": y2,
                         "dist": vca_distance(lab, y1, y2)})
        x = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (IN_W, IN_H)).astype(np.float32)
        x = ((x / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)
        out = self.lane.run(None, {self.lane.get_inputs()[0].name: x})[0][0]
        poly = lane_area(ufld_lanes(out, w, h), h)
        cp = collision_point(dets, poly)
        lv = self.state.update(cp["dist"] if cp else None)
        if cp is not None:
            cp = {**cp, "box": tuple(v / s for v in cp["box"])}
        return lv, cp, s


def is_finite(v) -> bool:
    return v is not None and math.isfinite(v)
