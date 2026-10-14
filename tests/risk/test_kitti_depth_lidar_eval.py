from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]


def _load():
    path = REPO / "scripts/risk/kitti_depth_lidar_eval.py"
    spec = importlib.util.spec_from_file_location("kitti_depth_lidar_eval", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_depth_metrics_known_absrel_delta1():
    mod = _load()
    # GT: [[10, 20], [40, 0]] — last invalid
    # Pred: [[12, 20], [40, 5]] — AbsRel on valid: |2|/10 + 0 + 0 = 0.2/3? wait 3 valid? gt 10,20,40 (0 invalid)
    # Actually 0 is invalid; three valid pixels: absrel = (0.2 + 0 + 0)/3 = 0.0666...
    # delta1: ratios max(p/g,g/p): 1.2, 1.0, 1.0 — all < 1.25 → 1.0
    gt = np.array([[10.0, 20.0], [40.0, 0.0]], dtype=np.float32)
    pred = np.array([[12.0, 20.0], [40.0, 5.0]], dtype=np.float32)
    m = mod.depth_metrics_arrays(pred, gt)
    assert m["n"] == 3
    assert m["absrel"] == pytest.approx((0.2 + 0.0 + 0.0) / 3.0)
    assert m["delta1"] == pytest.approx(1.0)
    assert m["sqrel"] == pytest.approx((4.0 / 10.0 + 0.0 + 0.0) / 3.0)

    # Pixel beyond 80 m excluded
    gt2 = np.array([[10.0, 90.0]], dtype=np.float32)
    pred2 = np.array([[10.0, 90.0]], dtype=np.float32)
    m2 = mod.depth_metrics_arrays(pred2, gt2)
    assert m2["n"] == 1
    assert m2["absrel"] == pytest.approx(0.0)


def test_depth_gate_evaluation():
    mod = _load()
    protocol = json.loads(
        (REPO / "configs/risk/kitti_full_protocol_v1.json").read_text(encoding="utf-8")
    )
    good = {
        "pixel_weighted": {"absrel": 0.05, "delta1": 0.95},
        "image_mean": {"absrel": 0.05, "delta1": 0.95},
    }
    gates = mod.evaluate_gates(good, protocol)
    assert gates["overall"] == "GO"
    bad = {
        "pixel_weighted": {"absrel": 0.5, "delta1": 0.5},
        "image_mean": {},
    }
    gates_bad = mod.evaluate_gates(bad, protocol)
    assert gates_bad["overall"] == "NO-GO"


def test_pool_metrics_image_vs_pixel():
    mod = _load()
    per = [
        {"absrel": 0.1, "delta1": 1.0, "sqrel": 0.0, "rmse": 0.0, "rmselog": 0.0, "delta2": 1.0, "delta3": 1.0},
        {"absrel": 0.3, "delta1": 0.5, "sqrel": 0.0, "rmse": 0.0, "rmselog": 0.0, "delta2": 1.0, "delta3": 1.0},
    ]
    pooled = mod.pool_metrics(per, pixel_counts=[10, 90])
    assert pooled["image_mean"]["absrel"] == pytest.approx(0.2)
    assert pooled["pixel_weighted"]["absrel"] == pytest.approx((0.1 * 10 + 0.3 * 90) / 100)


def test_intrinsics_and_camera_profile(tmp_path: Path):
    mod = _load()
    p = tmp_path / "K.txt"
    p.write_text("721.5 0 609.5\n0 721.5 172.8\n0 0 1\n", encoding="utf-8")
    k = mod.load_intrinsics_k(p)
    assert k.shape == (3, 3)
    assert k[0, 0] == pytest.approx(721.5)
    prof = mod.camera_profile_from_intrinsics(k, 1242, 375)
    assert prof["width"] == 1242
    assert prof["fx"] == pytest.approx(721.5)


def test_help_smoke():
    mod = _load()
    with pytest.raises(SystemExit) as ei:
        mod.main(["--help"])
    assert ei.value.code == 0
