"""Synthetic tests for UFLD decode candidates (protocol ufld_decode_protocol_v1)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
PIPELINE = ROOT / "scripts" / "lane" / "phone_pipeline_pc.py"
SELECT = ROOT / "scripts" / "lane" / "ufld_decode_select.py"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def pipe():
    return _load(PIPELINE, "phone_pipeline_pc_ufld")


@pytest.fixture(scope="module")
def sel():
    return _load(SELECT, "ufld_decode_select")


def _historical_full_decode(logits, top, ch, W, GRID=200, ROWS=18, LANES=4):
    """Inline copy of the pre-L4 ufld_lanes post-ONNX loop (for bit-identity)."""
    arr = np.asarray(logits, dtype=np.float32).reshape(GRID + 1, ROWS, LANES)
    step = 799.0 / (GRID - 1.0)
    loc = np.zeros((ROWS, LANES))
    for orow in range(ROWS):
        srow = ROWS - 1 - orow
        for ln in range(LANES):
            col = arr[:, srow, ln]
            if int(np.argmax(col)) == GRID:
                continue
            p = np.exp(col[:GRID] - col[:GRID].max())
            p /= p.sum()
            loc[orow, ln] = float((p * (np.arange(GRID) + 1)).sum())
    out = []
    for ln in range(LANES):
        if (loc[:, ln] > 0).sum() <= 2:
            continue
        pts = []
        for r in range(ROWS):
            if loc[r, ln] <= 0:
                continue
            cx = loc[r, ln] * step * 1640.0 / 800.0 - 1.0
            cy = 590.0 - r * 20.0 - 1.0
            mx, my = cx / 1640.0 * 799.0, cy / 590.0 * 287.0
            pts.append((mx * (W - 1.0) / 799.0, top + my * (ch - 1.0) / 287.0))
        out.append({"pts": np.array(pts)})
    return out


def _unimodal_logits(peak: int = 100) -> np.ndarray:
    grid, rows, lanes_n = 200, 18, 4
    logits = np.full((grid + 1, rows, lanes_n), -20.0, dtype=np.float32)
    logits[grid, :, :] = 20.0
    logits[grid, :, 1] = -20.0
    for r in range(rows):
        logits[peak, r, 1] = 20.0
    return logits


def _bimodal_col(peak: int = 50, second: int = 150, second_logit: float = 19.0) -> np.ndarray:
    """One column (201,) with background low and two peaks among 200 cells."""
    col = np.full(201, -20.0, dtype=np.float32)
    col[peak] = 20.0
    col[second] = second_logit
    col[200] = -20.0
    return col


def test_full_bit_identical_to_historical(pipe):
    logits = _unimodal_logits(99)
    top, ch, W = 0, 590, 1640
    got = pipe.ufld_decode_logits(logits, "full", top, ch, W)
    ref = _historical_full_decode(logits, top, ch, W)
    assert len(got) == len(ref) == 1
    assert got[0]["pts"].shape == ref[0]["pts"].shape
    assert np.array_equal(got[0]["pts"], ref[0]["pts"])


def test_local1_unimodal_within_half_cell(pipe):
    # Sharp unimodal: local1 expectation ≈ full within ±0.5 cell index
    col = np.full(201, -40.0, dtype=np.float32)
    col[80] = 30.0
    col[200] = -40.0
    full, _ = pipe.ufld_row_location(col, "full")
    local, _ = pipe.ufld_row_location(col, "local1")
    assert abs(full - local) <= 0.5


def test_gate_drops_bimodal_keeps_unimodal(pipe):
    # Bimodal: second peak far away, ratio high → drop at tau 0.3
    bi = _bimodal_col(peak=40, second=120, second_logit=19.5)
    p = np.exp(bi[:200] - bi[:200].max())
    p /= p.sum()
    am = int(np.argmax(p))
    mask = np.ones(200, dtype=bool)
    mask[max(0, am - 3) : min(200, am + 4)] = False
    ratio = float(p[mask].max()) / float(p.max())
    assert ratio > 0.3

    loc_gate, dropped = pipe.ufld_row_location(bi, "gate:0.3")
    assert dropped is True
    assert loc_gate == 0.0

    uni = np.full(201, -40.0, dtype=np.float32)
    uni[90] = 25.0
    uni[200] = -40.0
    loc_u, dropped_u = pipe.ufld_row_location(uni, "gate:0.3")
    assert dropped_u is False
    assert loc_u > 0.0


def test_selection_rule_f1_floor_and_tie_order(sel):
    # D1 higher parity but F1 too low → not eligible; D0 and D2_0.5 tie on parity → D0 wins
    rows = [
        {"name": "D0", "decode": "full", "parity": 0.90, "f1": 0.700},
        {"name": "D1", "decode": "local1", "parity": 0.99, "f1": 0.690},  # below floor 0.695
        {"name": "D2_0.5", "decode": "gate:0.5", "parity": 0.90, "f1": 0.698},
        {"name": "D2_0.2", "decode": "gate:0.2", "parity": 0.90, "f1": 0.697},
        {"name": "R1", "decode": "full", "parity": 0.90, "f1": 0.700},
    ]
    out = sel.apply_selection_rule(rows, f1_d0=0.700)
    assert out["selected"] == "D0"
    assert "D1" not in out["eligible"]
    assert out["tie_break"][0] == "D0"

    # Strictly higher parity wins even if more complex
    rows2 = [
        {"name": "D0", "decode": "full", "parity": 0.88, "f1": 0.700},
        {"name": "D2_0.3", "decode": "gate:0.3", "parity": 0.92, "f1": 0.699},
        {"name": "R1", "decode": "gate:0.3", "parity": 0.91, "f1": 0.699},
    ]
    out2 = sel.apply_selection_rule(rows2, f1_d0=0.700)
    assert out2["selected"] == "D2_0.3"

    # Among D2 ties prefer largest tau
    rows3 = [
        {"name": "D2_0.2", "decode": "gate:0.2", "parity": 0.95, "f1": 0.700},
        {"name": "D2_0.5", "decode": "gate:0.5", "parity": 0.95, "f1": 0.700},
        {"name": "D2_0.4", "decode": "gate:0.4", "parity": 0.95, "f1": 0.700},
    ]
    out3 = sel.apply_selection_rule(rows3, f1_d0=0.700)
    assert out3["selected"] == "D2_0.5"


def test_sampling_exclusion(sel):
    candidates = [f"driver/a/{i:05d}.jpg" for i in range(500)]
    selected, excluded = sel.sample_excluding_seed_sample(
        candidates, n=200, seed=18, exclude_seed=17, exclude_n=300
    )
    assert len(excluded) == 300
    assert len(selected) == 200
    assert set(selected).isdisjoint(set(excluded))
    # Deterministic
    selected2, excluded2 = sel.sample_excluding_seed_sample(
        candidates, n=200, seed=18, exclude_seed=17, exclude_n=300
    )
    assert selected == selected2
    assert excluded == excluded2

    # test-sample style: exclude by id set
    exclude_rels = set(sel.deterministic_sample(candidates, 200, 17))
    picked = sel.sample_excluding_ids(candidates, n=200, seed=19, exclude_rels=exclude_rels)
    assert len(picked) == 200
    assert set(picked).isdisjoint(exclude_rels)
