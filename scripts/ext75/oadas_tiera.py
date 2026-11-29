"""amendment 75 tier A: open-adas (vietanhdev, MIT) forward collision warning = the existing documented port scripts/ext_fcw/open_adas_fcw.py
(danger zone = car width x speed * 1.5 s in a bird's-eye view, warning when detections overlap it by > 10 px, speed >= 25 km/h, frame resized
to a 384 px longer side, detections score >= 0.4 and >= 10 px) on OUR D-d detector, because the open-adas CenterNet weights cannot be
downloaded (amendment 59b). The bird's-eye camera model comes from the dataset calibration (pinhole over a flat road:
open_adas_fcw.calibration_from_camera with fx = fy, principal point, camera height and pitch from the horizon row), as the original needs a
physical calibration carpet (disclosed). open-adas counts ALL its classes incl. traffic lights / signs; D-d has no such classes (disclosed).
A warning is reported as level 2 (open-adas has one audible warning level); the lead row is the hit box with the largest bottom y.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ext_fcw"))
import open_adas_fcw as oa  # noqa: E402

DD_TO_OA = {"pedestrian": 0, "rider": 1, "car": 2, "bus": 3, "truck": 4, "bicycle": 5, "motorcycle": 6}


class OadasSystem:
    def __init__(self, det_weights: str):
        from ultralytics import YOLO
        self.det = YOLO(det_weights)
        self.bv = None
        self.size = None

    def reset(self, dataset: str, seq: str, calib: dict) -> None:
        w, h = int(calib["w"]), int(calib["h"])
        k = (calib["fy"], calib["fy"], w / 2.0, h / 2.0)
        pitch = oa.pitch_from_horizon(calib["cy"], calib["fy"], h / 2.0)
        self.bv = oa.BirdViewModel(**oa.calibration_from_camera(k, (w, h), float(calib["cam_h"]), pitch))
        self.size = (w, h)
        self.rw, self.rh = oa.resized_size(w, h)

    def step(self, frame, t_s, v_ego):
        r = self.det.predict(frame, imgsz=960, conf=0.25, verbose=False)[0]
        sx, sy = self.rw / frame.shape[1], self.rh / frame.shape[0]
        boxes = []
        for b, c, k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()):
            cls = DD_TO_OA.get(self.det.names[int(k)])
            if cls is not None:
                boxes.append(oa.Box(b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy, cls, float(c)))
        rb = oa.filter_boxes(boxes)
        v_kmh = (v_ego or 0.0) * 3.6
        warn, _ = oa.is_in_danger(self.bv, self.rw, self.rh, rb, v_kmh)
        if not warn:
            return 0, None
        zone = self.bv.danger_zone(self.rw, self.rh, oa.danger_distance_m(v_kmh))
        hit = [b for b in rb if np.count_nonzero(oa.cv2.bitwise_and(zone, oa.object_mask([b], self.rw, self.rh))) > 0]
        b = max(hit or rb, key=lambda q: q.y2)
        d = self.bv.box_distance(b, self.rw, self.rh)
        names = {v: k for k, v in DD_TO_OA.items()}
        return 2, {"box": (b.x1 / sx, b.y1 / sy, b.x2 / sx, b.y2 / sy), "range": d if d >= 0 else None, "conf": b.score,
                   "cls": names.get(b.cls, "car"), "track_id": 1}
