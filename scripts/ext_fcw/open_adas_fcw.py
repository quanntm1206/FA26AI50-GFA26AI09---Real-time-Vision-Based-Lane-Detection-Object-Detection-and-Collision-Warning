"""amendment 59b: port of the open-adas (vietanhdev/open-adas, MIT, commit 4b739267d5da402730fcec697b4c8646f39f8ac1) forward collision warning.

Third-party source read only at E:/ext/open-adas; cited as OA:<file>:<line> (paths relative to src/).

FCW path, end to end (the C++ pipeline runs it per detector frame, MainWindow::objectDetectionThread):
  OA:ui/main_window.cpp:209   frame = car_status current image, resized so its longer side is 384 (OA:sensors/car_status.cpp:182-203, IMG_MAX_SIZE 384 config.h:7)
  OA:ui/main_window.cpp:216   objects = ObjectDetector::detect (CenterNet ResNet18 BDD 384x384, OA:configs/config_object_detection.h:4-26: score >= 0.4 (visThresh :16),
                              10 classes person rider car bus truck bike motor traffic_light traffic_sign train; objects smaller than 10 px in w or h dropped,
                              OA:perception/object_detection/object_detector.cpp:52-59, MIN_OBJECT_SIZE :10)
  OA:ui/main_window.cpp:221   CollisionWarningController::calculateDistance (distance label only, not used by the warning rule)
  OA:ui/main_window.cpp:227   car_status->setCollisionWarning(isInDangerSituation(image.size(), objects))
  OA:ui/warnings/collision_warning_controller.cpp:68-95  isInDangerSituation:
       :71-73  speed (km/h, CAN) < MIN_SPEED_FOR_COLLISION_WARNING (25, OA:configs/config.h:27) -> no warning
       :75     danger_distance = speed / 3.6 * 1.5  (m; OA:sensors/car_status.cpp:128-130 getDangerDistance, 1.5 s headway)
       :76     danger zone = bird's-eye rectangle (car width x danger_distance ahead of the car) warped to the image (OA:perception/camera_model/birdview_model.cpp:71-94)
       :78-84  object mask = every detected box (ALL classes, including traffic_light / traffic_sign) filled
       :86-91  warning iff countNonZero(danger_zone AND object_mask) > 10 pixels (image of the resized frame)
  OA:sensors/car_status.cpp:132-143  setCollisionWarning: is_warning false -> true starts a warning (begin_time, should_notify); the audible alert repeats every
       COLLISION_WARNING_INTERVAL 0.5 s (config.h:28, car_status.cpp:145-161) while the condition holds. Onset (this port) = rising edge of is_warning.
Distance model (OA:perception/camera_model/birdview_model.cpp, camera_model.cpp): a calibration carpet (car_width, carpet_width, car_to_carpet_distance, carpet_length m)
  seen at four image points (tl, tr, br, bl; OA:camera_model.cpp:11-70, normalised by the image size) defines the homography image -> bird's-eye image 1000 x 10000
  with the carpet at (250, 8000)-(750, 8500) (birdview_model.h:11-15):  width ratio = carpet_width / 500, height ratio = carpet_length / 500 (m/px, :11-14),
  car_y = 8500 + car_to_carpet_distance / height ratio (:15-16), car width px = car_width / width ratio (:17), distance of a box = (car_y - max bird y of its bottom-left and
  bottom-right corners) * height ratio, -1 if negative (collision_warning_controller.cpp:39-65, birdview_model.cpp:58-69).
The camera-model input (the four image points) is re-derived here from a pinhole camera over a flat road (A73: fx = fy = 1278.3, principal point (960, 540), height and pitch from
the amendment 58 calibration {cx, v0, H}; the original needs a physical carpet), disclosed.

NOT PORTED: the detector (CenterNet ctdet ONNX + TensorRT decode). The README-linked model archives are not downloadable (see the amendment 59b report); `Detector` raises
DetectorUnavailable. Everything after the detections (rule, camera model, onsets) is exercised by tests/ext_fcw/test_open_adas_fcw.py on synthetic boxes.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# ---- OA:configs/config.h, config_object_detection.h ----
MIN_SPEED_FOR_COLLISION_WARNING_KMH = 25.0      # config.h:27
HEADWAY_S = 1.5                                  # car_status.cpp:129
MIN_OBJECT_SIZE = 10                             # config_object_detection.h:10 (px of the resized frame)
VIS_THRESH = 0.4                                 # config_object_detection.h:16
IMG_MAX_SIZE = 384                               # config.h:7
OVERLAP_PIXELS = 10                              # collision_warning_controller.cpp:89 (> 10)
CLASS_NAMES = ["person", "rider", "car", "bus", "truck", "bike", "motor", "traffic_light", "traffic_sign", "train"]

# ---- birdview_model.h:11-15 ----
BIRD_W, BIRD_H = 1000, 10000
FOUR_POINTS = np.array([[250, 8000], [750, 8000], [750, 8500], [250, 8500]], np.float32)   # tl, tr, br, bl


class DetectorUnavailable(RuntimeError):
    """The open-adas detector model could not be obtained / run."""


class Detector:
    def __init__(self, *_a, **_k) -> None:
        raise DetectorUnavailable("ctdet_bdd_resnet18_384.onnx is not available: the README OneDrive archive returns 403 and the docs Google Drive folder 404")


@dataclass(frozen=True)
class Box:
    x1: float
    y1: float
    x2: float
    y2: float
    cls: int = 2
    score: float = 1.0


def resized_size(w: int, h: int, max_size: int = IMG_MAX_SIZE) -> tuple[int, int]:
    """CarStatus::resizeByMaxSize (car_status.cpp:182-203): unchanged when both sides < max_size, else the longer side becomes max_size (cv::resize, round)."""
    if w < max_size and h < max_size:
        return w, h
    r = np.float32(max_size) / np.float32(w if w > h else h)
    return int(round(w * float(r))), int(round(h * float(r)))


class BirdViewModel:
    """birdview_model.cpp / camera_model.cpp."""

    def __init__(self, car_width: float, carpet_width: float, car_to_carpet_distance: float, carpet_length: float,
                 four_image_points_norm: np.ndarray) -> None:
        self.four_img = np.asarray(four_image_points_norm, np.float32).reshape(4, 2)    # tl, tr, br, bl in [0,1] image fractions (camera_model.cpp:63-68)
        self.w_ratio = np.float32(carpet_width) / (FOUR_POINTS[1, 0] - FOUR_POINTS[0, 0])            # :11-12 (four_points member, not the arguments)
        self.h_ratio = np.float32(carpet_length) / (FOUR_POINTS[2, 1] - FOUR_POINTS[1, 1])           # :13-14
        self.car_y = FOUR_POINTS[2, 1] + np.float32(car_to_carpet_distance) / self.h_ratio           # :15-16
        self.car_w_px = np.float32(car_width) / self.w_ratio                                         # :17
        self.h_img_to_bird = cv2.getPerspectiveTransform(self.four_img, FOUR_POINTS)                 # transformPoints :50-54 (normalised image points)

    def transform_points(self, pts_norm: np.ndarray) -> np.ndarray:
        p = np.asarray(pts_norm, np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(p, self.h_img_to_bird).reshape(-1, 2)

    def distance_to_car(self, y: float) -> float:
        d = float((self.car_y - np.float32(y)) * self.h_ratio)       # :64
        return -1.0 if d < 0 else d                                  # :65-67

    def box_distance(self, b: Box, img_w: int, img_h: int) -> float:
        """collision_warning_controller.cpp:47-63: bottom-right and bottom-left corners (normalised), max bird y."""
        pts = [(b.x2 / img_w, b.y2 / img_h), (b.x1 / img_w, b.y2 / img_h)]
        t = self.transform_points(np.array(pts, np.float32))
        return self.distance_to_car(float(max(t[0, 1], t[1, 1])))

    def danger_zone(self, img_w: int, img_h: int, danger_distance: float) -> np.ndarray:
        """birdview_model.cpp:71-94: filled bird rectangle (ints truncated as in C++) warped to the image with the inverse homography (bilinear)."""
        tl_y = int(self.car_y - np.float32(danger_distance) / self.h_ratio)
        tl_x = int(np.float32(BIRD_W) / 2 - self.car_w_px / 2)
        br_x = int(tl_x + self.car_w_px)
        br_y = int(self.car_y - 1)
        mask = np.zeros((BIRD_H, BIRD_W), np.uint8)
        w, h = br_x - tl_x, br_y - tl_y
        if w > 0 and h > 0:
            # cv::rectangle(Rect(x, y, w, h), filled) covers [x, x + w - 1] x [y, y + h - 1]
            x0, y0 = max(tl_x, 0), max(tl_y, 0)
            mask[y0:max(min(tl_y + h, BIRD_H), y0), x0:max(min(tl_x + w, BIRD_W), x0)] = 255
        inv = cv2.getPerspectiveTransform(FOUR_POINTS, (self.four_img * np.array([img_w, img_h], np.float32)).astype(np.float32))   # :84-87
        return cv2.warpPerspective(mask, inv, (img_w, img_h))


def danger_distance_m(speed_kmh: float) -> float:
    return float(np.float32(speed_kmh) / np.float32(3.6) * np.float32(HEADWAY_S))


def object_mask(boxes: list[Box], img_w: int, img_h: int) -> np.ndarray:
    """:78-84 cv::rectangle(Point(x1, y1), Point(x2, y2), filled): inclusive corners, int-truncated."""
    m = np.zeros((img_h, img_w), np.uint8)
    for b in boxes:
        cv2.rectangle(m, (int(b.x1), int(b.y1)), (int(b.x2), int(b.y2)), 255, -1)
    return m


def filter_boxes(boxes: list[Box]) -> list[Box]:
    """object_detector.cpp:52-59 (+ visThresh 0.4 of the detector decode)."""
    return [b for b in boxes if b.score >= VIS_THRESH and b.x2 - b.x1 >= MIN_OBJECT_SIZE and b.y2 - b.y1 >= MIN_OBJECT_SIZE]


def is_in_danger(bv: BirdViewModel, img_w: int, img_h: int, boxes: list[Box], speed_kmh: float) -> tuple[bool, int]:
    """collision_warning_controller.cpp:68-95. Returns (warning, overlap pixels). Boxes are in the resized frame (img_w x img_h)."""
    if speed_kmh < MIN_SPEED_FOR_COLLISION_WARNING_KMH:
        return False, 0
    zone = bv.danger_zone(img_w, img_h, danger_distance_m(speed_kmh))
    n = int(np.count_nonzero(cv2.bitwise_and(zone, object_mask(boxes, img_w, img_h))))
    return n > OVERLAP_PIXELS, n


# ---- camera model for a pinhole camera over a flat road (replaces the physical carpet) ----
A73_K = (1278.3, 1278.3, 960.0, 540.0)           # fx, fy, cx, cy of the 1920 x 1080 frame (amendment 52)
A73_SIZE = (1920, 1080)


def pitch_from_horizon(v0: float, fy: float, cy: float) -> float:
    """Camera pitched down by theta puts the horizon at v0 = cy - fy tan(theta)."""
    return math.atan((cy - v0) / fy)


def ground_to_pixel(k: tuple[float, float, float, float], height: float, pitch: float, x: float, z: float) -> tuple[float, float]:
    """Ground point (x right, z forward, metres from the camera foot point) -> pixel; yaw 0, camera `height` m above the road, pitched down by `pitch` rad."""
    fx, fy, cx, cy = k
    yc, zc = height * math.cos(pitch) - z * math.sin(pitch), height * math.sin(pitch) + z * math.cos(pitch)
    return cx + fx * x / zc, cy + fy * yc / zc


def calibration_from_camera(k: tuple[float, float, float, float], size: tuple[int, int], height: float, pitch: float, car_width: float = 1.8,
                            carpet_width: float = 3.0, car_to_carpet_distance: float = 5.0, carpet_length: float = 30.0) -> dict:
    """Virtual carpet on the road: near edge `car_to_carpet_distance` m ahead of the camera (= the car reference line), `carpet_length` m long, `carpet_width` m wide,
    symmetric about the camera axis. Returns the BirdViewModel arguments (four image points normalised by `size`; order tl, tr, br, bl = far-left, far-right, near-right, near-left)."""
    z0, z1, hw = car_to_carpet_distance, car_to_carpet_distance + carpet_length, carpet_width / 2.0
    pts = [ground_to_pixel(k, height, pitch, -hw, z1), ground_to_pixel(k, height, pitch, hw, z1),
           ground_to_pixel(k, height, pitch, hw, z0), ground_to_pixel(k, height, pitch, -hw, z0)]
    norm = np.array([[u / size[0], v / size[1]] for u, v in pts], np.float32)
    return {"car_width": car_width, "carpet_width": carpet_width, "car_to_carpet_distance": car_to_carpet_distance,
            "carpet_length": carpet_length, "four_image_points_norm": norm}


def bird_view_for_a73(v0: float, height: float, k: tuple[float, float, float, float] = A73_K, size: tuple[int, int] = A73_SIZE) -> BirdViewModel:
    return BirdViewModel(**calibration_from_camera(k, size, height, pitch_from_horizon(v0, k[1], k[3])))


# ---- run: detections + speeds -> onsets ----
ONSET_COLS = ["t_s", "track_box", "distance_m", "reason"]


def onsets_from_detections(frames: list[tuple[float, list[Box], float]], bv: BirdViewModel, img_w: int, img_h: int,
                           orig_size: tuple[int, int]) -> list[dict]:
    """frames: (t_s, boxes in original-frame pixels, speed km/h). Boxes are mapped to the resized frame (object_detector.cpp:46-47), filtered, ruled.
    Onset = is_warning rising edge (state starts False, car_status.cpp:132-143)."""
    sx, sy = img_w / orig_size[0], img_h / orig_size[1]
    prev, out = False, []
    for t, boxes, v in frames:
        rb = filter_boxes([Box(b.x1 * sx, b.y1 * sy, b.x2 * sx, b.y2 * sy, b.cls, b.score) for b in boxes])
        warn, n = is_in_danger(bv, img_w, img_h, rb, v)
        if warn and not prev:
            zone = bv.danger_zone(img_w, img_h, danger_distance_m(v))
            hit = [b for b in rb if np.count_nonzero(cv2.bitwise_and(zone, object_mask([b], img_w, img_h))) > 0]
            b = max(hit or rb, key=lambda q: q.y2)
            d = bv.box_distance(b, img_w, img_h)
            out.append({"t_s": round(t, 3), "track_box": f"{CLASS_NAMES[b.cls] if 0 <= b.cls < len(CLASS_NAMES) else b.cls}:{b.x1 / sx:.0f},{b.y1 / sy:.0f},{b.x2 / sx:.0f},{b.y2 / sy:.0f}",
                        "distance_m": round(d, 2), "reason": f"speed={v:.1f}km/h danger_dist={danger_distance_m(v):.1f}m overlap_px={n}"})
        prev = warn
    return out


def write_onsets(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=ONSET_COLS)
        w.writeheader()
        w.writerows(rows)
