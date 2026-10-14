"""Synthetic tests for phone CULane eval: lines.txt, Kotlin decode parity, gate."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "lane" / "phone_lane_culane_eval.py"


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("phone_lane_culane_eval", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_help_exits_zero():
    import subprocess
    import sys

    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0
    assert "--max-images" in completed.stdout
    assert "--split" in completed.stdout
    assert "Smoke" in completed.stdout or "max-images 20" in completed.stdout


def test_lines_txt_writer_format(mod, tmp_path):
    lanes = [
        np.array([[10.0, 500.0], [20.5, 480.25], [30.0, 460.0]], dtype=np.float64),
        np.array([[100.0, 500.0], [110.0, 480.0]], dtype=np.float64),
    ]
    text = mod.lanes_to_lines_txt(lanes)
    assert text.endswith("\n")
    rows = text.strip().splitlines()
    assert len(rows) == 2
    assert rows[0] == "10.000 500.000 20.500 480.250 30.000 460.000"
    assert rows[1] == "100.000 500.000 110.000 480.000"
    # too-short lane dropped
    assert mod.lanes_to_lines_txt([np.array([[1.0, 2.0]])]) == ""
    out = tmp_path / "a" / "b.lines.txt"
    mod.write_lines_txt(out, lanes)
    assert out.read_text(encoding="utf-8") == text


def test_gate_phone_vs_pc_pass_and_fail(mod):
    ok = mod.evaluate_gate_phone_vs_pc(clrnet_f1=0.785, ufld_f1=0.690)
    assert ok["pass"] is True
    assert ok["models"]["clrnet"]["pass"] is True
    assert ok["models"]["ufld"]["pass"] is True
    # CLRNet below pc-delta (0.7806) fails even if above floor
    bad_c = mod.evaluate_gate_phone_vs_pc(clrnet_f1=0.780, ufld_f1=0.690)
    assert bad_c["pass"] is False
    assert bad_c["models"]["clrnet"]["pass"] is False
    # UFLD below pc-delta (0.6835)
    bad_u = mod.evaluate_gate_phone_vs_pc(clrnet_f1=0.790, ufld_f1=0.680)
    assert bad_u["models"]["ufld"]["pass"] is False
    # missing scores fail
    missing = mod.evaluate_gate_phone_vs_pc(clrnet_f1=None, ufld_f1=0.69)
    assert missing["pass"] is False


def _synthetic_clrnet_pred() -> np.ndarray:
    """One high-confidence lane + one overlapping duplicate for NMS."""
    pred = np.full((4, 78), -10.0, dtype=np.float32)
    for i, score01 in ((0, 5.0), (1, 4.0), (2, -5.0), (3, -5.0)):
        pred[i, 0] = 0.0
        pred[i, 1] = score01  # high conf for 0,1
        pred[i, 2] = 0.2  # start_y
        pred[i, 3] = 0.5
        pred[i, 4] = 0.0
        pred[i, 5] = 0.6  # length norm
        for k in range(72):
            pred[i, 6 + k] = 0.45 + 0.001 * k
    # near-duplicate offsets for NMS
    pred[1, 6:] = pred[0, 6:] + 0.0001
    return pred


def test_clrnet_decode_parity_vs_kotlin_port(mod):
    from adas_baselines.lane.rv3 import clrnet_decode as CD

    pred = _synthetic_clrnet_pred()
    ref = CD.decode(pred)
    got = mod.kotlin_clrnet_decode(pred)
    assert len(got) == len(ref)
    assert len(got) >= 1
    for a, b in zip(got, ref):
        assert a.shape == b.shape
        assert np.allclose(a, b, atol=1e-3, rtol=0.0)


def test_ufld_decode_parity_vs_kotlin_port(mod):
    grid, rows, lanes_n = 200, 18, 4
    logits = np.full((grid + 1, rows, lanes_n), -20.0, dtype=np.float32)
    # background wins for all except lane 1
    logits[grid, :, :] = 20.0
    logits[grid, :, 1] = -20.0
    for r in range(rows):
        logits[99, r, 1] = 20.0
    flat = logits.reshape(-1)
    phone = mod.phone_ufld_decode_from_logits(logits, width=1640, height=590)
    kotlin = mod.kotlin_ufld_decode(flat, source_w=1640, source_h=590)
    assert len(phone) == 1
    assert len(kotlin) == 1
    assert phone[0].shape == kotlin[0].shape
    assert np.allclose(phone[0], kotlin[0], atol=1e-5, rtol=0.0)
    # all background -> empty
    empty_logits = np.full((grid + 1, rows, lanes_n), -20.0, dtype=np.float32)
    empty_logits[grid, :, :] = 20.0
    assert mod.phone_ufld_decode_from_logits(empty_logits) == []
    assert mod.kotlin_ufld_decode(empty_logits.reshape(-1)) == []


def test_compare_prediction_trees(mod, tmp_path):
    fields = ["/driver/00000.jpg", "/driver/00001.jpg"]
    a = tmp_path / "a"
    b = tmp_path / "b"
    lane = [np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])]
    for root, fields_local in ((a, fields), (b, fields)):
        for f in fields_local:
            mod.write_lines_txt(mod.prediction_path(root, f), lane)
    assert mod.compare_prediction_trees(a, b, fields)["pass"] is True
    # perturb one
    mod.write_lines_txt(
        mod.prediction_path(b, fields[0]),
        [np.array([[1.0, 2.0], [3.0, 4.0], [9.0, 6.0]])],
    )
    bad = mod.compare_prediction_trees(a, b, fields)
    assert bad["pass"] is False
    assert bad["n_mismatch"] == 1


def test_gate_thresholds_match_protocol(mod):
    # thresholds: max(pc - 0.01, floor)
    g = mod.evaluate_gate_phone_vs_pc(clrnet_f1=0.7806, ufld_f1=0.6835)
    assert math.isclose(g["models"]["clrnet"]["threshold"], 0.7806)
    assert math.isclose(g["models"]["ufld"]["threshold"], 0.6835)
    assert g["pass"] is True
