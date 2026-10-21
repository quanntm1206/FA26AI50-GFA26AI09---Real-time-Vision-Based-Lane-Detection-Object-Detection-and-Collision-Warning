"""Synthetic tests for E1 truck size stats and the prior evaluator. No images, no GPU."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

PKG = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PKG / "machine" / "exp"), str(PKG / "machine"), str(PKG / "runtime")]

import truck_prior_eval as EV  # noqa: E402
import truck_size_stats as SS  # noqa: E402


def _ann(token, instance, size, lidar=1):
    return {
        "token": token,
        "instance_token": instance,
        "size": size,
        "num_lidar_pts": lidar,
        "sample_token": "s",
        "translation": [0, 0, 0],
        "rotation": [1, 0, 0, 0],
    }


def _write_nuscenes(root: Path):
    cats = [
        ("vehicle.truck", "t"),
        ("vehicle.trailer", "r"),
        ("vehicle.construction", "c"),
        ("vehicle.bus.rigid", "br"),
        ("vehicle.bus.bendy", "bb"),
        ("vehicle.car", "car"),
    ]
    (root / "category.json").write_text(json.dumps([
        {"token": token, "name": name} for name, token in cats
    ]), encoding="utf-8")
    instances = [
        {"token": "i1", "category_token": "t"},
        {"token": "i2", "category_token": "t"},
        {"token": "i3", "category_token": "r"},
        {"token": "i4", "category_token": "r"},
        {"token": "i5", "category_token": "c"},
        {"token": "i6", "category_token": "br"},
        {"token": "i7", "category_token": "bb"},
        {"token": "i8", "category_token": "car"},
    ]
    # i1 has two identical annotations so it still counts once.
    annotations = [
        _ann("a1", "i1", [2.0, 6.0, 2.0]),
        _ann("a1b", "i1", [2.0, 6.0, 2.0]),
        _ann("a2", "i2", [2.0, 8.0, 4.0]),
        _ann("a3", "i3", [2.5, 12.0, 4.0]),
        _ann("a4", "i4", [2.5, 14.0, 6.0]),
        _ann("a5", "i5", [2.8, 6.0, 3.2]),
        _ann("a6", "i6", [2.9, 10.0, 3.4]),
        _ann("a7", "i7", [2.9, 12.0, 3.6]),
        _ann("a8", "i8", [1.8, 4.5, 1.5]),
    ]
    (root / "instance.json").write_text(json.dumps(instances), encoding="utf-8")
    (root / "sample_annotation.json").write_text(json.dumps(annotations), encoding="utf-8")


def test_instance_weighted_priors_and_bias(tmp_path):
    _write_nuscenes(tmp_path)
    loaded = SS.load_instance_sizes(tmp_path)
    report = SS.build_report(loaded)
    truck = report["categories_per_instance"]["vehicle.truck"]["height_m"]
    assert truck["n"] == 2
    assert truck["mean"] == pytest.approx(3.0)
    assert truck["median"] == pytest.approx(3.0)
    assert truck["std"] == pytest.approx(float(np.std([2.0, 4.0], ddof=1)))
    assert report["priors"]["P0"]["height_m"] == pytest.approx(4.0)
    assert report["priors"]["P0"]["n_instances"] == 4
    assert report["priors"]["P1"]["box_truck"]["height_m"] == pytest.approx(3.0)
    assert report["priors"]["P1"]["container_rig"]["height_m"] == pytest.approx(5.0)
    box_p0 = report["bias_h_true_over_h_prior_minus_1"]["box_truck"]["P0"]
    assert box_p0["median"] == pytest.approx(-0.25)
    rig_p1 = report["bias_h_true_over_h_prior_minus_1"]["container_rig"]["P1"]
    assert rig_p1["median"] == pytest.approx(0.0)
    assert "vehicle.truck" in report["published_crosscheck"]
    out = tmp_path / "out.json"
    written = SS.write_report(tmp_path, out)
    assert written["input_sha256"]["sample_annotation.json"]
    with pytest.raises(SystemExit):
        SS.write_report(tmp_path, out)


def _box(camera, height_m, width_m, range_m):
    fy = camera["fy"]
    box_h = fy * height_m / range_m
    box_w = camera["fx"] * width_m / range_m
    v2 = camera["cy"] + fy * camera["camera_height_m"] / range_m
    u = camera["cx"]
    return [u - box_w / 2.0, v2 - box_h, u + box_w / 2.0, v2]


def _camera():
    return {
        "fx": 800.0, "fy": 800.0, "cx": 640.0, "cy": 360.0,
        "image_width": 1280, "image_height": 720,
        "camera_height_m": 1.5, "camera_pitch_deg": 0.0,
        "bumper_offset_m": 0.0, "bbox_sigma_px": 2.0,
    }


def _priors():
    def dims(h, w=2.5, length=7.0, sigma=0.4):
        return {"height_m": h, "width_m": w, "length_m": length, "sigma_m": sigma}
    return {"P0": dims(3.5), "box_truck": dims(3.0), "container_rig": dims(4.0), "heavy_truck": dims(3.37)}


def _approach(track_id, group, height, ranges, probs):
    camera = _camera()
    frames = []
    for index, distance in enumerate(ranges):
        frames.append({
            "t": index * 0.1,
            "gt_range_m": distance,
            "box_xyxy": _box(camera, height, 2.5, distance),
            "subtype_probs": probs,
            "yaw_deg": 0.0,
        })
    return {"track_id": track_id, "group": group, "frames": frames}


def test_phone_formula_matches_hand_calc():
    gap, sigma = EV.phone_size_range(3.2128, 0.4144, 100.0, 1000.0, 1.6)
    assert gap == pytest.approx(1000.0 * 3.2128 / 100.0 - 1.6)
    assert sigma > 0


def test_size_cue_bias_and_majority_and_ttc():
    rig_probs = {"articulated_truck": 0.9, "single_unit_truck": 0.05, "pickup": 0.03, "work_van": 0.02}
    box_probs = {"single_unit_truck": 0.91, "articulated_truck": 0.04, "pickup": 0.03, "work_van": 0.02}
    ranges = [30 - i for i in range(11)]  # 30 .. 20 m, closing 10 m/s
    tracks = [
        _approach(f"rig{i}", "container_rig", 4.0, ranges, rig_probs) for i in range(4)
    ] + [
        _approach(f"box{i}", "box_truck", 3.0, ranges, box_probs) for i in range(4)
    ]
    camera = _camera()
    result = EV.study_condition(tracks, camera, _priors(), cue="pc_fusion", n_boot=200, seed=17)
    size_p0 = result["modes"]["P0"]["size_or_phone"]["absrel"]["container_rig"]["all"]["absrel"]
    size_p1 = result["modes"]["P1"]["size_or_phone"]["absrel"]["container_rig"]["all"]["absrel"]
    # Rear view: height and width cues. Width prior matches truth, so AbsRel is not the full height bias,
    # but the split prior must still beat the merged prior on the tall group.
    assert size_p1 < size_p0
    assert size_p1 == pytest.approx(0.0, abs=0.02)
    boot = result["bootstrap"]["absrel_p0_minus_p1_container_size"]
    assert boot["ci95"][0] > 0
    assert result["modes"]["P1"]["size_or_phone"]["flicker_rate"] == pytest.approx(0.0)
    assert result["modes"]["P1"]["size_or_phone"]["head_accuracy"] == pytest.approx(1.0)
    last = result["modes"]["P1"]["fused"]["ttc_distance"]
    assert last["mae_s"] is not None and last["mae_s"] < 0.15
    assert result["decision"]["checks"]["container_size_cue_improves_ci_gt_0"] is True


def test_noisy_flicker_and_oracle_and_production_map():
    frames_probs = []
    camera = _camera()
    frames = []
    for index in range(6):
        probs = {"articulated_truck": 0.8, "single_unit_truck": 0.1, "pickup": 0.05, "work_van": 0.05}
        if index % 2:
            probs = {"single_unit_truck": 0.8, "articulated_truck": 0.1, "pickup": 0.05, "work_van": 0.05}
        frames.append({
            "t": index * 0.1,
            "gt_range_m": 25.0,
            "box_xyxy": _box(camera, 4.0, 2.5, 25.0),
            "subtype_probs": probs,
        })
        frames_probs.append(probs)
    track = {"track_id": "flip", "group": "container_rig", "frames": frames}
    thr = EV.experiment_thresholds()
    noisy = EV.assigned_groups(track, "P1-noisy", thr)
    assert noisy[0] == "container_rig" and noisy[1] == "box_truck"
    smooth = EV.assigned_groups(track, "P1", thr)
    assert len(set(smooth)) == 1 and smooth[0] is None  # 3 and 3 tie -> P0
    frozen = EV.load_thresholds()
    produced = EV.assigned_groups(track, "P1-production", frozen)
    assert produced[0] == "heavy_truck"
    protocol = PKG / "protocol" / "vehicle_type_inference_v1.json"
    before = protocol.read_bytes()
    EV.study_condition([track], camera, _priors(), cue="phone", n_boot=50, seed=17)
    assert protocol.read_bytes() == before


def test_stationary_ttc_is_not_closing_and_disagreement_abstains():
    camera = _camera()
    frames = [{
        "t": index * 0.1,
        "gt_range_m": 25.0,
        "box_xyxy": _box(camera, 3.0, 2.5, 25.0),
        "subtype_probs": {"single_unit_truck": 0.9, "articulated_truck": 0.05, "pickup": 0.03, "work_van": 0.02},
    } for index in range(8)]
    rows = EV.predict_ranges(
        {"track_id": "still", "group": "box_truck", "frames": frames},
        camera, _priors(), "P0", EV.experiment_thresholds(),
        cue="pc_fusion", box_key="box_xyxy", prob_key="subtype_probs",
    )
    series = EV._ttc_series([row["t"] for row in rows], [row["fused_m"] for row in rows], 10)
    assert series[-1] is None
    bad_camera = dict(camera, bbox_sigma_px=0.5)
    bad_priors = _priors()
    bad_priors["P0"] = {"height_m": 3.0, "width_m": 2.5, "length_m": 7.0, "sigma_m": 0.01}
    tall = [{
        "t": 0.0,
        "gt_range_m": 30.0,
        "box_xyxy": _box(bad_camera, 4.0, 2.5, 30.0),
        "subtype_probs": {"articulated_truck": 0.9, "single_unit_truck": 0.05, "pickup": 0.03, "work_van": 0.02},
    }]
    bad_rows = EV.predict_ranges(
        {"track_id": "bad", "group": "container_rig", "frames": tall},
        bad_camera, bad_priors, "P0", EV.experiment_thresholds(),
        cue="pc_fusion", box_key="box_xyxy", prob_key="subtype_probs",
    )
    assert bad_rows[0]["fused_m"] is None
    assert "CUE_DISAGREEMENT_3SIGMA" in bad_rows[0]["reason_codes"]


def test_decision_rule_edges():
    def boot(low, high, mean=None):
        return {"mean": mean if mean is not None else (low + high) / 2, "ci95": [low, high], "n_tracks": 8}

    def summary(box_abs):
        return {"absrel": {"box_truck": {"0-40": {"n": 10, "absrel": box_abs}}}}

    f1_ok = {"1.5": boot(-0.01, 0.02), "3.0": boot(0.0, 0.0)}
    adopted = EV.apply_decision(boot(0.02, 0.08), summary(0.2), summary(0.2), boot(-0.01, 0.04), f1_ok, boot(0.0, 0.0), 0.05, 0.2)
    assert adopted["adopt_split_prior"] is True
    assert adopted["subtype_head_bottleneck"] is True
    missed = EV.apply_decision(boot(-0.01, 0.08), summary(0.2), summary(0.2), boot(-0.01, 0.04), f1_ok, boot(0.0, 0.0), None, None)
    assert missed["adopt_split_prior"] is False
    worse_box = EV.apply_decision(boot(0.02, 0.08), summary(0.1), summary(0.2), boot(-0.01, 0.04), f1_ok, boot(0.0, 0.0), None, None)
    assert worse_box["checks"]["box_fused_0_40_not_worse"] is False
    worse_ttc = EV.apply_decision(boot(0.02, 0.08), summary(0.2), summary(0.19), boot(-0.4, -0.1), f1_ok, boot(0.0, 0.0), None, None)
    assert worse_ttc["checks"]["ttc_mae_not_worse"] is False
