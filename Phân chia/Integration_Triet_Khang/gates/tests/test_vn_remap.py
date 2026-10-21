"""VN class remap rule and the parallel-runner hook. Synthetic boxes only; no GPU."""
from __future__ import annotations

import json
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[2]
REPO = PKG.parents[1]
sys.path[:0] = [str(PKG / "runtime"), str(REPO / "object_rv2" / "parallel_pipeline")]

import parallel_runner as pr  # noqa: E402
import vn_class_remap as vr  # noqa: E402


def _box(label, xyxy, **extra):
    det = {"label": label, "confidence": 0.5, "xyxy": list(xyxy)}
    det.update(extra)
    return det


def test_containment_49_stays_pedestrian_51_becomes_rider():
    ped = _box("pedestrian", [0, 0, 100, 100], confidence=0.8)
    wide_49 = _box("motorcycle", [0, 0, 49, 100])
    out, stats = vr.vn_class_remap([ped, wide_49])
    assert out[0]["label"] == "pedestrian"
    assert "remapped_from" not in out[0]
    assert stats == {"pedestrian_to_rider": 0, "bicycle_to_motorcycle": 0}

    wide_51 = _box("motorcycle", [0, 0, 51, 100])
    out, stats = vr.vn_class_remap([ped, wide_51])
    assert out[0]["label"] == "rider"
    assert out[0]["remapped_from"] == "pedestrian"
    assert out[0]["confidence"] == 0.8
    assert stats["pedestrian_to_rider"] == 1
    assert stats["bicycle_to_motorcycle"] == 0


def test_bicycle_height_39_stays_40_becomes_motorcycle():
    short = _box("bicycle", [0, 0, 10, 39], track_id="b")
    out, stats = vr.vn_class_remap([short])
    assert out[0]["label"] == "bicycle" and out[0]["track_id"] == "b"
    assert stats["bicycle_to_motorcycle"] == 0

    tall = _box("bicycle", [0, 0, 10, 40], track_id="b")
    out, stats = vr.vn_class_remap([tall])
    assert out[0]["label"] == "motorcycle"
    assert out[0]["remapped_from"] == "bicycle"
    assert out[0]["track_id"] == "b"
    assert stats == {"pedestrian_to_rider": 0, "bicycle_to_motorcycle": 1}
    assert tall["label"] == "bicycle"


def test_rider_check_uses_original_bicycle_boxes():
    # The bicycle is tall enough to become a motorcycle in step 2. Step 1 must still
    # see that original bicycle box, so the pedestrian inside it becomes a rider.
    ped = _box("pedestrian", [0, 0, 20, 20])
    bike = _box("bicycle", [0, 0, 30, 50])
    car = _box("car", [0, 0, 5, 5], confidence=0.2)
    out, stats = vr.vn_class_remap([ped, bike, car])
    assert out[0]["label"] == "rider" and out[0]["remapped_from"] == "pedestrian"
    assert out[1]["label"] == "motorcycle" and out[1]["remapped_from"] == "bicycle"
    assert out[2]["label"] == "car" and "remapped_from" not in out[2]
    assert stats == {"pedestrian_to_rider": 1, "bicycle_to_motorcycle": 1}
    assert ped["label"] == "pedestrian" and bike["label"] == "bicycle"


def test_runner_off_leaves_labels_unchanged():
    dets = [
        _box("pedestrian", [0, 0, 20, 20]),
        _box("bicycle", [0, 0, 30, 80]),
    ]
    out, stats = pr.apply_vn_remap(dets, False)
    assert [d["label"] for d in out] == ["pedestrian", "bicycle"]
    assert all("remapped_from" not in d for d in out)
    assert stats == {"pedestrian_to_rider": 0, "bicycle_to_motorcycle": 0}
    assert dets[0]["label"] == "pedestrian"

    changed, stats_on = pr.apply_vn_remap(dets, True)
    assert changed[0]["label"] == "rider"
    assert changed[1]["label"] == "motorcycle"
    assert stats_on == {"pedestrian_to_rider": 1, "bicycle_to_motorcycle": 1}


def test_rider_only_keeps_bicycle_and_still_makes_rider():
    ped = _box("pedestrian", [0, 0, 20, 20])
    bike = _box("bicycle", [0, 0, 30, 50])
    out, stats = vr.vn_class_remap([ped, bike], bicycle_to_motorcycle=False)
    assert out[0]["label"] == "rider" and out[0]["remapped_from"] == "pedestrian"
    assert out[1]["label"] == "bicycle" and "remapped_from" not in out[1]
    assert stats == {"pedestrian_to_rider": 1, "bicycle_to_motorcycle": 0}
    assert bike["label"] == "bicycle"

    changed, stats_runner = pr.apply_vn_remap([ped, bike], "rider-only")
    assert changed[0]["label"] == "rider"
    assert changed[1]["label"] == "bicycle"
    assert stats_runner == {"pedestrian_to_rider": 1, "bicycle_to_motorcycle": 0}


def test_cli_records_vn_remap_flag(tmp_path):
    off = tmp_path / "off.json"
    assert pr.main(["--dummy", "--frames", "5", "--warmup", "1", "--vn-remap", "off", "--out", str(off)]) == 0
    doc = json.loads(off.read_text(encoding="utf-8"))
    assert doc["vn_remap"] == "off"
    assert doc["vn_remap_stats"] == {"pedestrian_to_rider": 0, "bicycle_to_motorcycle": 0}
    assert doc["schema"] == "object-rv2-parallel-v3"

    on = tmp_path / "on.json"
    assert pr.main(["--dummy", "--frames", "5", "--warmup", "1", "--out", str(on)]) == 0
    assert json.loads(on.read_text(encoding="utf-8"))["vn_remap"] == "on"

    rider = tmp_path / "rider.json"
    assert pr.main(["--dummy", "--frames", "5", "--warmup", "1", "--vn-remap", "rider-only", "--out", str(rider)]) == 0
    rider_doc = json.loads(rider.read_text(encoding="utf-8"))
    assert rider_doc["vn_remap"] == "rider-only"
    assert rider_doc["vn_remap_stats"] == {"pedestrian_to_rider": 0, "bicycle_to_motorcycle": 0}
