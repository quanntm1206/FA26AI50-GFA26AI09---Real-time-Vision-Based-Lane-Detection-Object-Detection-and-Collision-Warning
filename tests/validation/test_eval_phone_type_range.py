"""Synthetic tests for eval_phone_type_range gates / metrics (no datasets)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "validation" / "eval_phone_type_range.py"


def _load():
    spec = importlib.util.spec_from_file_location("eval_phone_type_range", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


mod = _load()


def test_build_parser_help():
    text = mod.build_parser().format_help()
    assert "--domain" in text
    assert "--gates" in text
    assert "--make-bench" in text


def test_bin_metrics_known():
    gt = [10.0, 30.0, 50.0, 70.0]
    pred = [11.0, 30.0, None, 70.0]
    m = mod.bin_metrics(pred, gt)
    assert m["0-20"]["n"] == 1
    assert m["0-20"]["absrel_p50"] == pytest.approx(0.1)
    assert m["20-40"]["absrel_p50"] == pytest.approx(0.0)
    assert m["0-40"]["n"] == 2
    assert m["40-80"]["coverage"] == pytest.approx(0.5)


def _method_block(phone_type_p50, phone_class_p50, pc_p50):
    def one(p50):
        return {
            "all": {
                "0-20": {"n": 1, "absrel_p50": p50},
                "20-40": {"n": 1, "absrel_p50": p50},
                "0-40": {"n": 2, "absrel_p50": p50},
                "40-80": {"n": 0},
            },
            "clear": {},
            "adverse": {},
            "by_blueprint": {},
        }

    return {
        "phone_type": one(phone_type_p50),
        "phone_class_prior": one(phone_class_p50),
        "pc_size_cue": one(pc_p50),
        "pc_fused": one(pc_p50),
    }


def test_gates_g1_g2_g3(tmp_path):
    carla = {"methods": _method_block(0.10, 0.15, 0.11)}
    kitti = {"methods": _method_block(0.12, 0.12, 0.10)}
    # G3: phone_type 0.12 <= phone_class 0.12 + 0.005
    cp = tmp_path / "carla.json"
    kp = tmp_path / "kitti.json"
    cp.write_text(json.dumps(carla), encoding="utf-8")
    kp.write_text(json.dumps(kitti), encoding="utf-8")
    out = tmp_path / "gates"
    decision = mod.run_gates(
        type("A", (), {
            "protocol": str(REPO / "configs/validation/phone_vehicle_type_protocol_v1.json"),
            "carla": str(cp),
            "kitti": str(kp),
            "out": str(out),
        })()
    )
    assert decision["gates"]["G1_carla_better_than_v1"]["pass"] is True
    assert decision["gates"]["G2_carla_close_to_pc"]["pass"] is True  # 0.10 <= 0.11+0.02
    assert decision["gates"]["G3_kitti_no_regression"]["pass"] is True
    assert decision["overall_pass"] is True
    assert (out / "decision.json").is_file()
    assert (out / "summary.md").is_file()
    assert (out / "chart_carla_bin_absrel.svg").is_file()


def test_gates_fail_g1(tmp_path):
    carla = {"methods": _method_block(0.20, 0.15, 0.11)}
    kitti = {"methods": _method_block(0.12, 0.12, 0.10)}
    cp = tmp_path / "carla.json"
    kp = tmp_path / "kitti.json"
    cp.write_text(json.dumps(carla), encoding="utf-8")
    kp.write_text(json.dumps(kitti), encoding="utf-8")
    out = tmp_path / "gates"
    decision = mod.run_gates(
        type("A", (), {
            "protocol": str(REPO / "configs/validation/phone_vehicle_type_protocol_v1.json"),
            "carla": str(cp),
            "kitti": str(kp),
            "out": str(out),
        })()
    )
    assert decision["gates"]["G1_carla_better_than_v1"]["pass"] is False
    assert decision["overall_pass"] is False


def test_vtype_parity_compare(tmp_path):
    phone = {
        "items": [
            {"id": "a", "box_i": 0, "top1": "low", "conf": 0.80},
            {"id": "b", "box_i": 0, "top1": "tall", "conf": 0.70},
        ]
    }
    pc = {
        "items": [
            {"id": "a", "box_i": 0, "top1": "low", "conf": 0.81},
            {"id": "b", "box_i": 0, "top1": "tall", "conf": 0.69},
        ]
    }
    pp = tmp_path / "phone.json"
    cp = tmp_path / "pc.json"
    pp.write_text(json.dumps(phone), encoding="utf-8")
    cp.write_text(json.dumps(pc), encoding="utf-8")
    r = mod.compare_vtype_parity(pp, cp)
    assert r["n"] == 2
    assert r["top1_identical_rate"] == pytest.approx(1.0)
    assert r["conf_abs_diff_p95"] == pytest.approx(0.01)
    assert r["gate_G4"]["pass"] is True


def test_classifier_stats():
    rows = [
        {"blueprint": "audi.tt", "vt_label": "low"},
        {"blueprint": "audi.tt", "vt_label": "low"},
        {"blueprint": "audi.tt", "vt_label": None},
        {"blueprint": "truck", "vt_label": "heavy_truck"},
    ]
    s = mod.classifier_stats(rows)
    assert s["audi.tt"]["decision_rate"] == pytest.approx(2 / 3)
    assert s["audi.tt"]["label_histogram"]["low"] == 2
