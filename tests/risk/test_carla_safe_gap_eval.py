from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from adas_baselines.risk.safe_gap import load_rule, required_gap_m

SPEC = importlib.util.spec_from_file_location(
    "carla_safe_gap_eval", Path(__file__).resolve().parents[2] / "scripts/risk/carla_safe_gap_eval.py"
)
ev = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ev)


def _protocol(speed_p95=1.0, f1=0.99):
    return {"gates": {"speed_p95_kmh": speed_p95, "f1_too_close_gt_range": f1}}


def _frame(ep, t, gt_speed, gt_gap, sim=None, sim_sig=0.05, pred_r=None, pred_rs=0.1, adverse=False):
    return {
        "episode": ep,
        "t_s": t,
        "gt_speed_mps": gt_speed,
        "gt_gap_m": gt_gap,
        "sim_gps_speed_mps": sim if sim is not None else gt_speed,
        "sim_gps_sigma_mps": sim_sig,
        "pred_range_m": pred_r if pred_r is not None else gt_gap,
        "pred_range_sigma_m": pred_rs,
        "weather_adverse": adverse,
    }


def _write_jsonl(path: Path, frames: list[dict]) -> None:
    path.write_text(chr(10).join(json.dumps(f) for f in frames) + chr(10), encoding="utf-8")


def test_perfect_predictions_go(tmp_path: Path):
    rule = load_rule()
    v = 70 / 3.6
    req, _, _ = required_gap_m(v, rule)
    frames = [
        _frame("e1", 0.0, v, req + 20),
        _frame("e1", 1.0, v, req - 10),
        _frame("e1", 2.0, v, req - 5),
        _frame("e1", 3.0, v, req + 30),
    ]
    ep = tmp_path / "ep.jsonl"
    _write_jsonl(ep, frames)
    proto = tmp_path / "proto.json"
    proto.write_text(json.dumps(_protocol()), encoding="utf-8")
    out = tmp_path / "out"
    ev.main(["--episodes", str(ep), "--protocol", str(proto), "--out", str(out)])
    result = json.loads((out / "eval.json").read_text(encoding="utf-8"))
    assert result["too_close_gt_range"]["f1"] == pytest.approx(1.0)
    assert result["decision"] == "GO"
    assert "too_close_pred_range" in result
    assert "coverage" in result["too_close_pred_range"]


def test_noisy_speed_nogo(tmp_path: Path):
    rule = load_rule()
    v = 70 / 3.6
    req, _, _ = required_gap_m(v, rule)
    # sim speed off by 3 m/s = 10.8 km/h > gate 1.0
    frames = [
        _frame("e1", 0.0, v, req + 20, sim=v + 3.0),
        _frame("e1", 1.0, v, req - 10, sim=v + 3.0),
    ]
    ep = tmp_path / "ep.jsonl"
    _write_jsonl(ep, frames)
    proto = tmp_path / "proto.json"
    proto.write_text(json.dumps(_protocol(speed_p95=1.0, f1=0.5)), encoding="utf-8")
    out = tmp_path / "out"
    ev.main(["--episodes", str(ep), "--protocol", str(proto), "--out", str(out)])
    result = json.loads((out / "eval.json").read_text(encoding="utf-8"))
    assert result["speed_error_kmh"]["p95"] > 1.0
    assert result["decision"] == "NO-GO"
    assert "speed_p95_kmh" in result["gate_failures"]


def test_warning_latency_known_onset(tmp_path: Path):
    rule = load_rule()
    v = 70 / 3.6
    req, _, _ = required_gap_m(v, rule)
    # GT TOO_CLOSE starts at t=2; pred catches at t=3 -> latency 1s
    frames = [
        _frame("e1", 0.0, v, req + 20),
        _frame("e1", 1.0, v, req + 10),
        _frame("e1", 2.0, v, req - 5, pred_r=req + 10),  # GT close, pred not
        _frame("e1", 3.0, v, req - 5, pred_r=req - 5),   # both close
        _frame("e1", 4.0, v, req - 5, pred_r=req - 5),
    ]
    # For latency we use pred_a = GT range + sim speed, so pred follows GT when sim==gt.
    # Use evaluate warning_latency on gt_range path: onset at 2, immediate pred -> 0
    # Force delayed by making sim missing early? Actually (a) uses gt range so too_close tracks GT.
    # Latency on (a) with perfect sim is 0. Spec: "latency computed on a known onset"
    # Check warning_latency helper directly with custom flags.
    enriched = []
    for fr in frames:
        req_i, _, _ = required_gap_m(fr["gt_speed_mps"], rule)
        fr = dict(fr)
        fr["_gt_too_close"] = fr["gt_gap_m"] < req_i
        enriched.append(fr)
    # delayed predictions: False, False, False, True, True
    flags = [False, False, False, True, True]
    lat = ev.warning_latencies(enriched, flags)
    assert lat["p50_s"] == pytest.approx(1.0)
    assert lat["missed"] == 0


def test_pred_range_reported_not_gating(tmp_path: Path):
    rule = load_rule()
    v = 70 / 3.6
    req, _, _ = required_gap_m(v, rule)
    # Perfect (a), terrible (b) — still GO if gates on (a) + speed pass
    frames = [
        _frame("e1", 0.0, v, req + 20, pred_r=1.0),  # pred says TOO_CLOSE wrongly
        _frame("e1", 1.0, v, req - 10, pred_r=req + 50),  # pred misses TOO_CLOSE
    ]
    ep = tmp_path / "ep.jsonl"
    _write_jsonl(ep, frames)
    proto = tmp_path / "proto.json"
    proto.write_text(json.dumps(_protocol(speed_p95=2.0, f1=0.9)), encoding="utf-8")
    out = tmp_path / "out"
    ev.main(["--episodes", str(ep), "--protocol", str(proto), "--out", str(out)])
    result = json.loads((out / "eval.json").read_text(encoding="utf-8"))
    assert result["too_close_gt_range"]["f1"] == pytest.approx(1.0)
    assert result["too_close_pred_range"]["f1"] < 1.0
    assert result["decision"] == "GO"
    assert "f1_too_close_pred_range" not in result["gate_failures"]
