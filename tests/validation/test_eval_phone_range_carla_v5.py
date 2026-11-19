"""Synthetic tests for eval_phone_range_carla_v5 (no CARLA data)."""
from __future__ import annotations

import gzip
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "validation" / "eval_phone_range_carla_v5.py"
spec = importlib.util.spec_from_file_location("eval_phone_range_carla_v5", SCRIPT)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


def test_bin_metrics_coverage_and_bias():
    gt = [10.0, 10.0, 30.0, 50.0]
    pred = [11.0, None, 27.0, 50.0]
    m = mod.bin_metrics(pred, gt)
    assert m["0-20"]["n"] == 2 and m["0-20"]["coverage"] == pytest.approx(0.5)
    assert m["0-20"]["absrel_p50"] == pytest.approx(0.1)
    assert m["20-40"]["signed_median_rel"] == pytest.approx(-0.1)
    assert m["0-40"]["n"] == 3
    assert m["40-80"]["absrel_p50"] == pytest.approx(0.0)


def test_run_end_to_end(tmp_path):
    runs = tmp_path / "runs" / "r1"
    runs.mkdir(parents=True)
    with gzip.open(runs / "track_frames.jsonl.gz", "wt", encoding="utf-8") as fh:
        fh.write(json.dumps({"frame_id": "f0", "detections": [{"track_id": "7", "broad_class": "car", "bbox_xyxy_px": [0, 100, 50, 164]}]}) + "\n")
    eps = tmp_path / "ep.jsonl"
    eps.write_text(json.dumps({"frame_id": "f0", "gt_gap_m": 14.0, "pred_range_m": 14.5, "lead_track_id": "7",
                               "lead_size_cue_m": 16.0, "weather_adverse": False}) + "\n", encoding="utf-8")
    cam = tmp_path / "cam.json"
    cam.write_text(json.dumps({"fy": 640.0}), encoding="utf-8")
    prior = tmp_path / "prior.json"
    prior.write_text(json.dumps({"classes": {"car": {"height_m": 1.6, "sigma_m": 0.2}}}), encoding="utf-8")
    args = type("A", (), {"episodes": str(eps), "runs_root": str(tmp_path / "runs"), "camera": str(cam),
                          "phone_prior": str(prior), "git_commit": "x", "out": str(tmp_path / "out")})()
    p = mod.run(args)
    # phone: 640*1.6/64 = 16.0 camera range -> 14.4 (app offset 1.6) / 14.375 (1.625)
    b = p["methods"]["phone_app"]["all"]["0-20"]
    assert b["absrel_p50"] == pytest.approx(abs(14.4 - 14.0) / 14.0)
    assert p["methods"]["pc_size_cue"]["all"]["0-20"]["absrel_p50"] == pytest.approx(abs(16.0 - 1.625 - 14.0) / 14.0)
    assert p["lead_box_missing"] == 0
