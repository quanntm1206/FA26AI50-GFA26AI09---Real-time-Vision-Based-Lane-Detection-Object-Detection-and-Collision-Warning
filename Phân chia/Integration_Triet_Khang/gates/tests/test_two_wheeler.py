"""Synthetic tests for two_wheeler grouping, schema, validator, and offline eval."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PKG / "machine"), str(PKG / "gates"), str(PKG / "machine" / "exp")]
from common import schema_errors  # noqa: E402
from checks import _validate_track_file  # noqa: E402
from two_wheeler import TwoWheelerGrouper, pair_two_wheelers  # noqa: E402
import two_wheeler_eval as E  # noqa: E402


def _det(label, box, tid=None, conf=0.9):
    return {
        "track_id": None if tid is None else str(tid),
        "label": label,
        "confidence": conf,
        "bbox_xyxy_px": [float(v) for v in box],
    }


def _frame(dets, two_wheelers=None, frame_index=0):
    row = {
        "schema": "track-frame-v1",
        "frame_id": f"s_{frame_index:06d}",
        "timestamp_ns": frame_index * 100_000_000,
        "image_wh": [1280, 720],
        "source": {"sequence_id": "s", "frame_index": frame_index},
        "model": {
            "model_id": "yolov10s",
            "task": "detect",
            "weights_sha256": "ab" * 32,
            "tracker": "botsort",
            "tracker_config_sha256": "cd" * 32,
        },
        "detections": [],
        "timing_ms": {"preprocess": 1, "inference": 5, "postprocess": 1, "tracking": 0.5},
    }
    for d in dets:
        x1, y1, x2, y2 = d["bbox_xyxy_px"]
        full = {
            "track_id": d.get("track_id"),
            "class_id": ["pedestrian", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle", "traffic light", "traffic sign"].index(d["label"]),
            "label": d["label"],
            "broad_class": {"pedestrian": "person", "rider": "person", "motorcycle": "motorcycle", "bicycle": "bicycle"}.get(d["label"]),
            "confidence": d["confidence"],
            "bbox_xyxy_px": d["bbox_xyxy_px"],
            "contact_point_px": [(x1 + x2) / 2, y2],
            "truncated": False,
            "mask": None,
            "mask_source": "none",
        }
        row["detections"].append(full)
    if two_wheelers is not None:
        row["two_wheelers"] = two_wheelers
    return row



def test_rider_on_bike_paired():
    dets = [
        _det("motorcycle", [100, 200, 200, 350], tid=10),
        _det("rider", [110, 150, 180, 280], tid=11),
    ]
    g = pair_two_wheelers(dets)
    assert len(g) == 1
    assert g[0]["pairing"] == "geometric" and g[0]["ridden"] is True
    assert set(g[0]["member_indices"]) == {0, 1}
    assert g[0]["subtype"] == "motorcycle" and g[0]["rider_label"] == "rider"
    assert g[0]["track_id"] == "10"
    assert g[0]["contact_point_px"] == [150.0, 350.0]  # vehicle bottom-centre


def test_pedestrian_beside_parked_bike_not_paired():
    dets = [
        _det("bicycle", [100, 200, 200, 350], tid=1),
        _det("pedestrian", [260, 180, 310, 350], tid=2),  # beside, low overlap
    ]
    g = pair_two_wheelers(dets)
    assert len(g) == 1 and g[0]["pairing"] == "single" and g[0]["ridden"] is False
    assert g[0]["member_indices"] == [0] and g[0]["rider_label"] is None


def test_strict_pedestrian_on_bike_paired():
    dets = [
        _det("motorcycle", [100, 200, 200, 350], tid=3),
        _det("pedestrian", [105, 160, 190, 300], tid=4),
    ]
    g = pair_two_wheelers(dets)
    assert len(g) == 1 and g[0]["ridden"] is True and g[0]["rider_label"] == "pedestrian"
    assert set(g[0]["member_indices"]) == {0, 1}


def test_two_riders_two_bikes_one_to_one():
    dets = [
        _det("motorcycle", [100, 200, 200, 350], tid=1),
        _det("rider", [110, 150, 180, 280], tid=2),
        _det("bicycle", [400, 200, 500, 350], tid=3),
        _det("rider", [410, 150, 480, 280], tid=4),
    ]
    g = pair_two_wheelers(dets)
    assert len(g) == 2
    assert all(x["pairing"] == "geometric" and len(x["member_indices"]) == 2 for x in g)
    members = [tuple(sorted(x["member_indices"])) for x in g]
    assert (0, 1) in members and (2, 3) in members


def test_unpaired_vehicle_ridden_false():
    g = pair_two_wheelers([_det("motorcycle", [100, 200, 200, 350], tid=9)])
    assert len(g) == 1 and g[0]["ridden"] is False and g[0]["pairing"] == "single"
    assert g[0]["rider_label"] is None and g[0]["subtype"] == "motorcycle"


def test_unpaired_rider_vehicle_missing():
    g = pair_two_wheelers([_det("rider", [110, 150, 180, 280], tid=8)])
    assert len(g) == 1 and g[0]["ridden"] is True and g[0]["subtype"] == "unknown"
    assert g[0]["track_id"] == "8" and g[0]["pairing"] == "single"



def test_memory_pairing_across_frames():
    gpr = TwoWheelerGrouper()
    # frame 0: geometric pair
    d0 = [
        _det("motorcycle", [100, 200, 200, 350], tid=20),
        _det("rider", [110, 150, 180, 280], tid=21),
    ]
    g0 = gpr.group(d0, 0)
    assert g0[0]["pairing"] == "geometric"
    # frame 1: rider shifted so vertical geometric fails, but horizontal overlap still >= 0.3
    d1 = [
        _det("motorcycle", [100, 200, 200, 350], tid=20),
        _det("rider", [120, 210, 170, 250], tid=21),  # top not < v.top -> geometric fail
    ]
    assert __import__("two_wheeler", fromlist=["pair_score"]).pair_score(d1[1], d1[0]) is None
    g1 = gpr.group(d1, 1)
    assert len(g1) == 1 and g1[0]["pairing"] == "memory"
    assert set(g1[0]["member_indices"]) == {0, 1}


def test_schema_accepts_old_and_new_rows():
    old = _frame([_det("car", [10, 10, 50, 50], tid=1)])
    # patch car broad_class
    old["detections"][0]["class_id"] = 2
    old["detections"][0]["broad_class"] = "car"
    assert schema_errors(old, "track_frame_v1") == []
    dets = [_det("motorcycle", [100, 200, 200, 350], tid=10), _det("rider", [110, 150, 180, 280], tid=11)]
    groups = pair_two_wheelers(dets)
    new = _frame(dets, two_wheelers=groups)
    assert schema_errors(new, "track_frame_v1") == []


def test_validator_rejects_bad_member_index_and_contact(tmp_path):
    dets = [_det("motorcycle", [100, 200, 200, 350], tid=10)]
    groups = pair_two_wheelers(dets)
    row = _frame(dets, two_wheelers=groups)
    bad = dict(row)
    bad["two_wheelers"] = [dict(groups[0], member_indices=[99])]
    path = tmp_path / "t.jsonl"
    path.write_text(json.dumps(bad) + chr(10), encoding="utf-8", newline=chr(10))
    errs, _ = _validate_track_file(path, "detect")
    assert any("bad member_indices" in e for e in errs)
    bad2 = dict(row)
    bad2["two_wheelers"] = [dict(groups[0], contact_point_px=[0.0, 0.0])]
    path2 = tmp_path / "t2.jsonl"
    path2.write_text(json.dumps(bad2) + chr(10), encoding="utf-8", newline=chr(10))
    errs2, _ = _validate_track_file(path2, "detect")
    assert any("contact_point_px outside" in e for e in errs2)


def test_validator_accepts_valid_two_wheelers(tmp_path):
    dets = [_det("motorcycle", [100, 200, 200, 350], tid=10), _det("rider", [110, 150, 180, 280], tid=11)]
    groups = pair_two_wheelers(dets)
    row = _frame(dets, two_wheelers=groups)
    path = tmp_path / "ok.jsonl"
    path.write_text(json.dumps(row) + chr(10), encoding="utf-8", newline=chr(10))
    errs, _ = _validate_track_file(path, "detect")
    assert errs == []



def test_eval_math_on_synthetic_kitti(tmp_path):
    # GT Cyclist union-like box; preds: separate rider + bicycle that cover it when united
    kitti = tmp_path / "kitti"
    (kitti / "training" / "label_02").mkdir(parents=True)
    # frame 0: trunc=0 occ=0 height=100
    label = "0 1 Cyclist 0 0 0 100 200 200 300 0 0 0 0 0 0 0" + chr(10)
    (kitti / "training" / "label_02" / "0000.txt").write_text(label, encoding="utf-8", newline=chr(10))
    tracks = tmp_path / "tracks"
    tracks.mkdir()
    dets = [
        _det("bicycle", [100, 240, 200, 300], tid=1),
        _det("rider", [110, 200, 190, 270], tid=2),
    ]
    row = _frame(dets, frame_index=0)
    # strip two_wheelers so eval recomputes
    jl = tracks / "0000.jsonl"
    jl.write_text(json.dumps(row) + chr(10), encoding="utf-8", newline=chr(10))
    out = tmp_path / "out"
    rc = E.main(["--kitti", str(kitti), "--tracks-dir", str(tracks), "--sequences", "0000", "--out", str(out)])
    assert rc == 0
    doc = json.loads((out / "two_wheeler_eval.json").read_text(encoding="utf-8"))
    assert doc["n_gt_cyclist"] == 1
    assert doc["recall_at_iou_0_5"]["union"] == 1.0
    # rider or vehicle alone may miss IoU 0.5 vs full cyclist box; union should be best
    assert doc["best_iou_mean"]["union"] >= doc["best_iou_mean"]["rider"]
    assert doc["best_iou_mean"]["union"] >= doc["best_iou_mean"]["vehicle"]
    assert doc["objects_per_gt_cyclist_mean"]["rider_and_vehicle"] >= 1
    assert doc["objects_per_gt_cyclist_mean"]["two_wheeler_union"] == 1.0


def test_class_mapping_v2_keeps_v1_bdd_to_broad():
    v1 = json.loads((PKG / "contracts" / "class_mapping_v1.json").read_text(encoding="utf-8"))
    v2 = json.loads((PKG / "contracts" / "class_mapping_v2.json").read_text(encoding="utf-8"))
    assert v2["bdd_to_broad"] == v1["bdd_to_broad"]
    assert "two_wheeler" in v2

