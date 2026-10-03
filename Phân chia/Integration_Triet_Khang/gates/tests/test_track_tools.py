"""machine/track_tools.py: KITTI evaluator semantics + track_frame_v1 record building (no GPU / ultralytics needed)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
PKG = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PKG / "machine"), str(PKG / "gates")]
import track_tools as T  # noqa: E402
from common import schema_errors  # noqa: E402

BOX_A, BOX_B = [100, 100, 200, 200], [400, 100, 500, 200]


def _seq(frames, ids_a, ids_b):
    gt = {f: [(1, "Car", BOX_A), (2, "Car", BOX_B)] for f in range(frames)}
    pred = {f: [(ids_a[f], "car", BOX_A), (ids_b[f], "car", BOX_B)] for f in range(frames)}
    return gt, pred


def test_perfect_tracking():
    gt, pred = _seq(10, ["7"] * 10, ["8"] * 10)
    s = T.summarize([T.evaluate_sequence(gt, pred, "Car")])
    assert s["MOTA"] == 1.0 and s["IDF1"] == 1.0 and s["ID_switches"] == 0


def test_identity_swap_counts_switch_and_lowers_idf1():
    gt, pred = _seq(10, ["7"] * 5 + ["9"] * 5, ["8"] * 10)      # object A gets a new id half way
    s = T.summarize([T.evaluate_sequence(gt, pred, "Car")])
    assert s["ID_switches"] == 1 and s["MOTA"] == pytest.approx(1 - 1 / 20) and s["IDF1"] < 1.0


def test_missed_and_false_and_dontcare():
    gt = {0: [(1, "Car", BOX_A), (-1, "DontCare", [600, 100, 700, 200])]}
    pred = {0: [("5", "car", [610, 110, 690, 190]), ("6", "car", [800, 300, 900, 400])]}  # one in DontCare, one false
    s = T.summarize([T.evaluate_sequence(gt, pred, "Car")])
    assert s["FN"] == 1 and s["FP"] == 1 and s["GT"] == 1


def test_van_is_ignored_not_fn():
    gt = {0: [(3, "Van", BOX_A)]}
    s = T.summarize([T.evaluate_sequence(gt, {0: [("1", "car", BOX_A)]}, "Car")])
    assert s["FP"] == 0 and s["FN"] == 0 and s["GT"] == 0


def test_detection_record_fields_and_mask_clipping():
    d = T.detection_record("pedestrian", 0.9, [0.5, 50, 40, 120], 4.0, [[-5, 60], [30, 60], [45, 130]], 1280, 720)
    assert d["broad_class"] == "person" and d["track_id"] == "4" and d["truncated"] is True
    assert d["contact_point_px"] == [(0.5 + 40) / 2, 120]
    xs = [p[0] for p in d["mask"]["polygons"][0]]; ys = [p[1] for p in d["mask"]["polygons"][0]]
    assert min(xs) >= 0.5 and max(xs) <= 40 and max(ys) <= 120
    frame = {"schema": "track-frame-v1", "frame_id": "s_000000", "timestamp_ns": 0, "image_wh": [1280, 720],
             "source": {"sequence_id": "s", "frame_index": 0},
             "model": {"model_id": "yolo11s-seg", "task": "segment", "weights_sha256": "ab" * 32, "tracker": "bytetrack",
                       "tracker_config_sha256": "cd" * 32},
             "detections": [d], "timing_ms": {"preprocess": 1, "inference": 5, "postprocess": 1, "tracking": 0.5}}
    assert schema_errors(frame, "track_frame_v1") == []


def test_no_mask_for_detect_model():
    d = T.detection_record("traffic sign", 0.5, [10, 10, 20, 20], None, None, 1280, 720)
    assert d["mask"] is None and d["mask_source"] == "none" and d["broad_class"] is None and d["track_id"] is None
