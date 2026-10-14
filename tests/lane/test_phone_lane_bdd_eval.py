"""Synthetic tests for phone BDD lane eval (no real BDD images/labels)."""
from __future__ import annotations

import importlib.util
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "lane" / "phone_lane_bdd_eval.py"


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("phone_lane_bdd_eval", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_help_exits_zero():
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0
    assert "--bdd-labels" in completed.stdout
    assert "--bdd-images" in completed.stdout
    assert "--max-images" in completed.stdout
    assert "--provider" in completed.stdout


def test_crop_spec_port_1280x720_and_1640x590():
    from adas_baselines.lane.app_crop import DEFAULT_CROP_TOP_FRACTION, CropSpec

    assert math.isclose(DEFAULT_CROP_TOP_FRACTION, 0.17)
    # Hand-computed / Kotlin LaneTeachTest: CropSpec(1280, 720, 0.17)
    c720 = CropSpec(1280, 720, 0.17)
    assert c720.crop_height == 460
    assert c720.top == 122
    assert c720.bottom == 582
    # CULane-sized frame: crop fills the image (top coerced to 0)
    c_culane = CropSpec(1640, 590, 0.17)
    assert c_culane.crop_height == 590
    assert c_culane.top == 0
    assert c_culane.bottom == 590


def test_bezier_sampling(mod):
    # Straight cubic (collinear controls) from (0,0) to (100,100)
    p0 = np.array([0.0, 0.0])
    p1 = np.array([25.0, 25.0])
    p2 = np.array([75.0, 75.0])
    p3 = np.array([100.0, 100.0])
    curve = mod.cubic_bezier(p0, p1, p2, p3, 20)
    assert curve.shape == (20, 2)
    assert np.allclose(curve[0], p0)
    assert np.allclose(curve[-1], p3)
    # densify poly2d with C controls
    poly = {
        "vertices": [[0.0, 0.0], [25.0, 25.0], [75.0, 75.0], [100.0, 100.0]],
        "types": "LCCL",
    }
    dense = mod.densify_poly2d(poly, samples_per_segment=20)
    assert len(dense) >= 20
    assert np.allclose(dense[0], [0.0, 0.0])
    assert np.allclose(dense[-1], [100.0, 100.0], atol=1e-6)


def test_parallel_edge_merge_and_no_merge(mod):
    # Two near-parallel lines ~10 px apart → merge
    ys = np.arange(100.0, 501.0, 10.0)
    left = np.stack([np.full_like(ys, 200.0), ys], axis=1)
    right = np.stack([np.full_like(ys, 210.0), ys], axis=1)
    merged, n = mod.merge_parallel_edge_pairs([left, right], threshold_px=20.0)
    assert n == 1
    assert len(merged) == 1
    assert np.allclose(merged[0][:, 0], 205.0)

    # Far apart (~40 px) → no merge
    far = np.stack([np.full_like(ys, 240.0), ys], axis=1)
    kept, n2 = mod.merge_parallel_edge_pairs([left, far], threshold_px=20.0)
    assert n2 == 0
    assert len(kept) == 2

    # Exactly at threshold: mean |Δx| = 20 → do not merge (strict <)
    edge = np.stack([np.full_like(ys, 220.0), ys], axis=1)
    kept3, n3 = mod.merge_parallel_edge_pairs([left, edge], threshold_px=20.0)
    assert n3 == 0
    assert len(kept3) == 2


def test_category_direction_filter(mod):
    assert mod.keep_lane_label(
        {
            "category": "lane/single white",
            "attributes": {"laneDirection": "parallel"},
        }
    )
    assert not mod.keep_lane_label(
        {
            "category": "lane/crosswalk",
            "attributes": {"laneDirection": "parallel"},
        }
    )
    assert not mod.keep_lane_label(
        {
            "category": "lane/road curb",
            "attributes": {"laneDirection": "parallel"},
        }
    )
    assert not mod.keep_lane_label(
        {
            "category": "lane/single white",
            "attributes": {"laneDirection": "vertical"},
        }
    )
    assert not mod.keep_lane_label(
        {"category": "car", "attributes": {"laneDirection": "parallel"}}
    )
    # v1 json format (bdd100k_labels_images_val.json): category "lane", kind in laneType
    assert mod.keep_lane_label(
        {"category": "lane", "attributes": {"laneDirection": "parallel", "laneType": "double yellow"}}
    )
    assert not mod.keep_lane_label(
        {"category": "lane", "attributes": {"laneDirection": "parallel", "laneType": "road curb"}}
    )
    assert not mod.keep_lane_label(
        {"category": "lane", "attributes": {"laneDirection": "parallel", "laneType": "crosswalk"}}
    )


def test_gt_lines_txt_writer(mod, tmp_path):
    frame = {
        "name": "abc.jpg",
        "labels": [
            {
                "category": "lane/single white",
                "attributes": {"laneDirection": "parallel"},
                "poly2d": [
                    {
                        "vertices": [[100.0, 100.0], [110.0, 200.0], [120.0, 300.0]],
                        "types": "LLL",
                    }
                ],
            },
            {
                "category": "lane/crosswalk",
                "attributes": {"laneDirection": "parallel"},
                "poly2d": [
                    {"vertices": [[0.0, 0.0], [1.0, 100.0]], "types": "LL"}
                ],
            },
        ],
    }
    lanes, merges = mod.labels_to_gt_lanes(frame, height=720)
    assert merges == 0
    assert len(lanes) >= 1
    out = tmp_path / "abc.lines.txt"
    mod.write_lines_txt(out, lanes)
    text = out.read_text(encoding="utf-8")
    assert text.endswith("\n")
    parts = text.strip().split()
    assert len(parts) >= 4
    assert len(parts) % 2 == 0
    # empty GT for no kept lanes still writes empty file via write_lines_txt
    empty_frame = {"name": "empty.jpg", "labels": []}
    empty_lanes, _ = mod.labels_to_gt_lanes(empty_frame, height=720)
    assert empty_lanes == []
    empty_path = tmp_path / "empty.lines.txt"
    mod.write_lines_txt(empty_path, empty_lanes)
    assert empty_path.read_text(encoding="utf-8") == ""


def test_evaluator_command_custom_size(mod):
    from adas_baselines.lane.laneatt_finalize import (
        build_culane_evaluator_command,
        build_culane_evaluator_command_sized,
    )

    # existing CULane command unchanged
    base = build_culane_evaluator_command(
        executable="/bin/evaluate",
        culane_root="/data/culane",
        predictions="/pred",
        split_file="/list.txt",
        output_file="/out.txt",
    )
    assert "-c" in base and base[base.index("-c") + 1] == "1640"
    assert "-r" in base and base[base.index("-r") + 1] == "590"
    assert "-w" in base and base[base.index("-w") + 1] == "30"

    cmd = build_culane_evaluator_command_sized(
        executable="/bin/evaluate",
        anno_dir="/out/gt",
        predictions="/out/predictions/clrnet",
        image_dir="/images/val",
        split_file="/out/list.txt",
        output_file="/out/eval.txt",
        width=1280,
        height=720,
        lane_width=15,
    )
    assert cmd[cmd.index("-c") + 1] == "1280"
    assert cmd[cmd.index("-r") + 1] == "720"
    assert cmd[cmd.index("-w") + 1] == "15"
    assert cmd[cmd.index("-a") + 1] == "/out/gt/"
    assert cmd[cmd.index("-i") + 1] == "/images/val/"
    assert cmd[cmd.index("-d") + 1] == "/out/predictions/clrnet/"


def test_group_list_building(mod, tmp_path):
    entries = [
        {"name": "a.jpg", "timeofday": "daytime", "weather": "clear"},
        {"name": "b.jpg", "timeofday": "night", "weather": "rainy"},
        {"name": "c.jpg", "timeofday": "dawn-dusk", "weather": "clear"},
        {"name": "d.jpg", "timeofday": "daytime", "weather": "partly cloudy"},
    ]
    paths = mod.build_group_lists(entries, tmp_path)
    assert "timeofday_daytime" in paths
    assert "weather_clear" in paths
    assert "weather_partly_cloudy" in paths
    day = paths["timeofday_daytime"].read_text(encoding="utf-8").strip().splitlines()
    assert day == ["a.jpg", "d.jpg"]
    clear = paths["weather_clear"].read_text(encoding="utf-8").strip().splitlines()
    assert clear == ["a.jpg", "c.jpg"]


def test_normalize_timeofday(mod):
    assert mod.normalize_timeofday("dawn/dusk") == "dawn-dusk"
    assert mod.normalize_timeofday("Daytime") == "daytime"
