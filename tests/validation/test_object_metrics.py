"""Synthetic AP, class mapping, DontCare, and gate tests (no dataset I/O)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from adas_baselines.app.phone_yolo import (
    DetBox,
    ap_per_class_coco,
    evaluate_object_gates,
    filter_dontcare,
    map_kitti_type,
    map_pred_class_name,
    precision_recall_at_conf,
)

REPO = Path(__file__).resolve().parents[2]


def _load_script(name: str):
    path = REPO / "scripts" / "validation" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_ap_perfect_single_detection():
    pred_boxes = [np.array([[10.0, 10.0, 20.0, 20.0]])]
    pred_scores = [np.array([0.99])]
    pred_cls = [np.array([0])]
    gt_boxes = [np.array([[10.0, 10.0, 20.0, 20.0]])]
    gt_cls = [np.array([0])]
    m = ap_per_class_coco(pred_boxes, pred_scores, pred_cls, gt_boxes, gt_cls, [0])
    assert m["mAP50"] == pytest.approx(1.0)
    assert m["mAP50_95"] == pytest.approx(1.0)


def test_ap_miss_is_zero():
    pred_boxes = [np.zeros((0, 4))]
    pred_scores = [np.zeros(0)]
    pred_cls = [np.zeros(0, dtype=int)]
    gt_boxes = [np.array([[10.0, 10.0, 20.0, 20.0]])]
    gt_cls = [np.array([0])]
    m = ap_per_class_coco(pred_boxes, pred_scores, pred_cls, gt_boxes, gt_cls, [0])
    assert m["mAP50"] == pytest.approx(0.0)


def test_ap_known_half_recall():
    """One image: 2 GT, 1 perfect TP + 1 FP far away -> recall=0.5, AP50 ~ 0.5."""
    pred_boxes = [np.array([[0.0, 0.0, 10.0, 10.0], [100.0, 100.0, 110.0, 110.0]])]
    pred_scores = [np.array([0.9, 0.8])]
    pred_cls = [np.array([0, 0])]
    gt_boxes = [np.array([[0.0, 0.0, 10.0, 10.0], [50.0, 50.0, 60.0, 60.0]])]
    gt_cls = [np.array([0, 0])]
    m = ap_per_class_coco(
        pred_boxes, pred_scores, pred_cls, gt_boxes, gt_cls, [0], iou_thresholds=(0.50,)
    )
    assert m["mAP50"] == pytest.approx(0.5, abs=0.05)


def test_precision_recall_operating_point():
    pred_boxes = [np.array([[0.0, 0.0, 10.0, 10.0]])]
    pred_scores = [np.array([0.4])]
    pred_cls = [np.array([0])]
    gt_boxes = [np.array([[0.0, 0.0, 10.0, 10.0]])]
    gt_cls = [np.array([0])]
    pr = precision_recall_at_conf(
        pred_boxes, pred_scores, pred_cls, gt_boxes, gt_cls, conf=0.30, iou_thr=0.50
    )
    assert pr["precision"] == pytest.approx(1.0)
    assert pr["recall"] == pytest.approx(1.0)
    pr_high = precision_recall_at_conf(
        pred_boxes, pred_scores, pred_cls, gt_boxes, gt_cls, conf=0.50, iou_thr=0.50
    )
    assert pr_high["precision"] == pytest.approx(0.0)
    assert pr_high["recall"] == pytest.approx(0.0)


def test_kitti_class_mapping():
    assert map_kitti_type("Car") == "car"
    assert map_kitti_type("Van") == "car"
    assert map_kitti_type("Truck") == "truck"
    assert map_kitti_type("Pedestrian") == "pedestrian"
    assert map_kitti_type("Cyclist") == "bicycle_rider"
    assert map_kitti_type("Misc") is None
    assert map_pred_class_name("bicycle") == "bicycle_rider"
    assert map_pred_class_name("rider") == "bicycle_rider"
    assert map_pred_class_name("bus") is None


def test_dontcare_filtering_ioa():
    det = DetBox(0, 0, 10, 10, 0.9, 0, "car")
    # DontCare fully covers det -> IoA=1
    dc = DetBox(0, 0, 20, 20, 1.0, -1, "DontCare")
    assert filter_dontcare([det], [dc], ioa_thresh=0.5) == []
    # partial overlap small IoA
    dc2 = DetBox(9, 9, 20, 20, 1.0, -1, "DontCare")
    kept = filter_dontcare([det], [dc2], ioa_thresh=0.5)
    assert len(kept) == 1


def test_gate_evaluation_reproduce_and_phone():
    protocol_object = {
        "pc_recorded": {
            "yolov8s@640": {"mAP50": 0.5299, "mAP50_95": 0.2989},
            "yolov8s@960": {"mAP50": 0.5675, "mAP50_95": 0.3199},
            "source": "x",
        },
        "gate_reproduce": "within +/- 0.01",
        "gate_phone": "int8 mAP50 >= fp32 mAP50 - 0.03",
    }
    good = {
        "pc_models": {
            "yolov8s@640": {"mAP50_95": 0.3000},
            "yolov8s@960": {"mAP50_95": 0.3200},
        },
        "phone": {
            "fp32": {"mAP50": 0.40},
            "int8": {"mAP50": 0.38},
            "gap_vs_pc960": 0.05,
        },
    }
    gates = evaluate_object_gates(good, protocol_object)
    assert gates["gate_reproduce"]["pass"] is True
    assert gates["gate_phone"]["pass"] is True
    assert gates["overall"] == "GO"

    bad_phone = {
        "pc_models": good["pc_models"],
        "phone": {"fp32": {"mAP50": 0.40}, "int8": {"mAP50": 0.30}},
    }
    gates_bad = evaluate_object_gates(bad_phone, protocol_object)
    assert gates_bad["gate_phone"]["pass"] is False
    assert gates_bad["overall"] == "NO-GO"


def test_object_report_merge_and_charts(tmp_path: Path):
    mod = _load_script("object_report")
    pc = {
        "schema": "object-pc-detectors-bdd-v1",
        "models": [
            {"name": "yolov8s@640", "mAP50": 0.53, "mAP50_95": 0.30, "AP50_95_per_class": {"car": 0.4}},
            {"name": "yolov8s@960", "mAP50": 0.56, "mAP50_95": 0.32, "AP50_95_per_class": {"car": 0.45}},
        ],
    }
    phone_fp = {
        "schema": "object-phone-onnx-bdd-v1",
        "onnx": "yolov8s_a73_320.onnx",
        "mAP50": 0.41,
        "mAP50_95": 0.22,
        "operating_point": {"precision": 0.5, "recall": 0.4},
        "AP50_95_per_class": {"car": 0.3},
    }
    phone_i8 = {
        "schema": "object-phone-onnx-bdd-v1",
        "onnx": "yolov8s_a73_320_int8conv.onnx",
        "mAP50": 0.40,
        "mAP50_95": 0.21,
        "operating_point": {"precision": 0.49, "recall": 0.39},
        "AP50_95_per_class": {"car": 0.29},
    }
    p1 = tmp_path / "pc.json"
    p2 = tmp_path / "fp.json"
    p3 = tmp_path / "i8.json"
    for path, payload in ((p1, pc), (p2, phone_fp), (p3, phone_i8)):
        path.write_text(json.dumps(payload), encoding="utf-8")
    out = tmp_path / "report"
    protocol = REPO / "configs" / "validation" / "validation_protocol_v1.json"
    result = mod.run([p1, p2, p3], out, protocol=protocol)
    assert (out / "object_validation.json").is_file()
    assert (out / "summary.md").is_file()
    assert (out / "map_by_model.png").is_file()
    assert (out / "ap_by_class.png").is_file()
    assert "gates" in result
    assert result["gates"]["gate_reproduce"]["pass"] is True
    assert result["gates"]["gate_phone"]["pass"] is True


def test_kitti_label_parse_and_dontcare_helpers():
    common = _load_script("object_common")
    line = "0 1 Car 0 0 0 10 20 30 40 1.5 1.6 4.0 0 0 10 0"
    parsed = common.parse_kitti_label_line(line)
    assert parsed["frame"] == 0
    assert parsed["type"] == "Car"
    assert list(parsed["bbox"]) == pytest.approx([10, 20, 30, 40])

    kitti = _load_script("eval_kitti_cross_domain")
    # synthetic label file load via helper
    labels = "0 -1 DontCare -1 -1 -10 0 0 5 5 -1 -1 -1 -1 -1 -1 -1\n0 1 Pedestrian 0 0 0 1 1 2 2 1 1 1 0 0 5 0\n"
    label_path = Path(kitti.__file__).resolve()  # just to satisfy type; write tmp below
    assert label_path  # silence linter
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "0000.txt"
        p.write_text(labels, encoding="utf-8")
        gts, dcs = kitti.load_frame_labels(p, 0)
        assert len(dcs) == 1
        assert len(gts) == 1
        assert gts[0].class_name == "pedestrian"
