"""Phase F tests for the near-wheel label tool and the onboard predictor (synthetic data, no CARLA needed).

Run: PYTHONPATH=<carla_eval_py312> python -m pytest -q test_pipeline_ch.py
"""
from __future__ import annotations

import importlib.util
import inspect
import json
import os
import sys
from collections import deque
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
os.environ.setdefault("CH_PROTOCOL", "protocol_ch_v4.json")


def load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


L = load("label_v6", "label_ch_v6.py")
P = load("predictor", "predictor_ch.py")


def render_boundary(m: dict, y_line: float, xs: list[tuple[float, float]]) -> np.ndarray:
    """Synthetic semantic image: roadline tag 24 painted where the ground boundary y=y_line (x in given dash spans) projects."""
    tags = np.zeros((L.H, L.W), np.uint8)
    for x0, x1 in xs:
        for x in np.linspace(x0, x1, 400):
            for dy in np.linspace(-0.07, 0.07, 9):
                u, v = L.project(m, (x, y_line + dy, 0.0))
                if 0 <= u < L.W and 0 <= v < L.H:
                    tags[int(v), int(u)] = 24
    return tags


def fused_label(side: str, y_line: float, dashes) -> dict:
    sign = 1.0 if side == "right" else -1.0
    cx, cy = L.RULE["contact_x_m"], L.RULE["contact_y_m"][side]
    pts = np.concatenate([L.stripe_points(render_boundary(L.mount(k, side), y_line, dashes), L.mount(k, side))
                          for k, _ in L.CAMS.values()])
    pts = pts[(pts[:, 0] >= -8) & (pts[:, 0] <= 15) & (np.abs(pts[:, 1] - cy) <= 2.6)]
    lines = [ln for ln in L.fit_lines(pts, np.random.default_rng(0)) if ln["x"].min() < cx < ln["x"].max()]
    if not lines:
        return {"label": "unknown"}
    yb, unc = L.line_at(min(lines, key=lambda ln: abs(L.line_at(ln, cx)[0] - y_line)), cx)
    margin = (cy - yb) * sign
    if unc > L.RULE["unknown_if_uncertainty_m_gt"] or abs(margin) < unc:
        return {"label": "unknown"}
    return {"label": "crossed" if margin > 0 else "not_crossed", "boundary": yb}


def test_geometry_self_check_and_mirror():
    L.self_check()
    ur, vr = L.project(L.mount("label_camera", "right"), (1.25, 0.715, 0))
    ul, vl = L.project(L.mount("label_camera", "left"), (1.25, -0.715, 0))
    assert abs((ur + ul) - L.W) < 1e-6 and abs(vr - vl) < 1e-6  # left rig is the mirror image


@pytest.mark.parametrize("side", ["right", "left"])
def test_boundary_outside_wheel_is_not_crossed_and_inside_is_crossed(side):
    s = 1 if side == "right" else -1
    assert fused_label(side, s * 1.75, [(-6, 14)])["label"] == "not_crossed"
    assert fused_label(side, s * 0.40, [(-6, 14)])["label"] == "crossed"


def test_dashed_same_boundary_interpolates_across_gap():
    out = fused_label("right", 1.75, [(-6, -3), (6, 9)])  # gap over the wheel, dashes ahead and behind
    assert out["label"] == "not_crossed" and abs(out["boundary"] - 1.75) < 0.05


def test_dash_only_on_one_side_of_wheel_is_unknown():
    assert fused_label("right", 1.75, [(4, 9)])["label"] == "unknown"


def test_boundary_not_visible_is_unknown():
    assert fused_label("left", -9.0, [(-6, 14)])["label"] == "unknown"


def test_labeler_refuses_sealed_oracle():
    with pytest.raises(PermissionError):
        L.read_tags(HERE / "x" / "sealed_oracle" / "000.png")


def test_predictor_inputs_exclude_oracle_and_label_sources():
    params = list(inspect.signature(P.OnboardPredictor.step).parameters)
    assert params == ["self", "onboard_rgb", "timestamp_ns", "side"]
    src = inspect.getsource(P.cmd_features)
    for forbidden in ("label_sem", "inner_sem", "third_sem", "sealed_oracle", "label_rgb", "third_rgb"):
        assert forbidden not in src
    assert 'fr["paths"]["onboard"]' in src


def test_fail_closed_without_feature_and_temporal_age_limit():
    prof_b = {"variant": "baseline", "threshold_m": 0.0}
    prof_t = {"variant": "temporal_causal", "threshold_m": 0.0}
    assert P.decide(prof_b, None, 0, deque(), ["EGO_BOUNDARY_NOT_DETECTED"])["label"] == "unknown"
    h = deque()
    P.decide(prof_t, 0.3, 0, h, [])
    assert P.decide(prof_t, None, 100_000_000, h, [])["label"] == "crossed"  # 0.1 s old value still valid
    assert P.decide(prof_t, None, 700_000_000, h, [])["label"] == "unknown"  # > 0.5 s: dropped


def test_frozen_profile_and_immutable_outputs(tmp_path):
    prof = json.loads((HERE / "profile_town04_v1.json").read_text(encoding="utf-8"))
    assert prof["status"] == "frozen" and prof["town05_used"] is False
    assert prof["model"]["sha256"] == P.sha(P.ONNX)
    bad = tmp_path / "p.json"
    bad.write_text(json.dumps({**prof, "status": "draft"}))

    class A:  # evaluate must refuse a non-frozen profile
        features = str(HERE / "features_dev_town04_v4.json"); labels = str(HERE / "labels_dev_town04_v6.json")
        profile = str(bad); out = str(tmp_path / "m.json")
    with pytest.raises(SystemExit):
        P.cmd_evaluate(A)


def test_label_files_are_locked_and_unchanged():
    for name in ("dev_town04_v6", "test_town05_v6"):
        lock = json.loads((HERE / f"labels_{name}.lock.json").read_text(encoding="utf-8"))
        assert P.sha(HERE / f"labels_{name}.json") == lock["labels_sha256"]


def test_capture_frames_have_monotonic_unique_timestamps_and_hashes():
    rep = json.loads((HERE / "dev_town04_v4" / "capture_report.json").read_text(encoding="utf-8"))
    for ep in rep["episodes"]:
        ts = [f["timestamp_ns"] for f in ep["frames"]]
        assert ts == sorted(ts) and len(set(ts)) == len(ts)
        fr = ep["frames"][40]
        assert P.sha(HERE / "dev_town04_v4" / fr["paths"]["onboard"]) == fr["sha256"]["onboard"]
