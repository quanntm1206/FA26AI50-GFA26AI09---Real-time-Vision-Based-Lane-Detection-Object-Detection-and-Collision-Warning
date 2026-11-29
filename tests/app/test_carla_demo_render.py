"""Synthetic-only test for scripts/demo/carla_demo_render.py (no CARLA, no real captures)."""
from __future__ import annotations

import gzip
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
EP = "ep000_ClearNoon_30kmh_x0.5"
OFFSET = 1.625


def _load_script():
    path = ROOT / "scripts" / "demo" / "carla_demo_render.py"
    spec = importlib.util.spec_from_file_location("carla_demo_render_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_jsonl(path: Path, rows: list[dict], gz: bool = False) -> None:
    text = "".join(json.dumps(r) + "\n" for r in rows)
    if gz:
        with gzip.open(path, "wt", encoding="utf-8") as f:
            f.write(text)
    else:
        path.write_text(text, encoding="utf-8")


def _risk(fid: str, t_ns: int, range_m: float) -> dict:
    return {
        "schema": "track-range-risk-v1", "frame_id": fid, "timestamp_ns": t_ns, "track_id": "1",
        "fused": {"range_longitudinal_m": range_m, "range_sigma_m": 0.3, "stale": False},
        "lane_relation": {"relation": "SAME_LANE"},
    }


@pytest.fixture()
def synth(tmp_path: Path):
    cap = tmp_path / "capture"
    (cap / "frames" / EP).mkdir(parents=True)
    rows, fids = [], []
    # GT: 10 m/s => required 20 m (2 s headway). gaps 30 (SAFE), 10 (TOO_CLOSE), 25 (SAFE)
    for i, gap in enumerate((30.0, 10.0, 25.0)):
        img = np.full((48, 64, 3), 40 + 60 * i, dtype=np.uint8)
        ok, buf = cv2.imencode(".jpg", img)
        assert ok
        rel = f"frames/{EP}/{i:06d}.jpg"
        (cap / rel).write_bytes(buf.tobytes())
        fid = f"{EP}_{i:06d}"
        fids.append(fid)
        rows.append({
            "episode": EP, "frame_file": rel, "frame_id": fid, "t_s": 0.1 * i,
            "gt_speed_mps": 10.0, "gt_gap_m": gap, "weather": "ClearNoon", "weather_adverse": False,
            "sim_gps_speed_mps_L0": 10.0,
        })
    _write_jsonl(cap / "frames.jsonl", rows)

    # pipeline run in a deliberately mangled dir name; matched via source.sequence_id
    par = tmp_path / "runs" / "run__mangled_dir" / "runtime" / "parallel"
    par.mkdir(parents=True)
    t0 = 1_000_000_000
    track = [
        {"schema": "track-frame-v1", "frame_id": fid, "timestamp_ns": t0 + i * 100_000_000,
         "source": {"sequence_id": EP, "frame_index": i},
         "detections": [{"track_id": "1", "label": "car", "broad_class": "car",
                         "bbox_xyxy_px": [20.0, 15.0, 40.0, 30.0]}]}
        for i, fid in enumerate(fids)
    ]
    _write_jsonl(par / "track_frames.jsonl.gz", track, gz=True)
    lanes = [{"schema": "lane-frame-v1", "frame_id": fid, "lanes": [
        {"lane_index": 0, "points_px": [[10.0, 47.0], [25.0, 20.0]]}]} for fid in fids]
    _write_jsonl(par / "lane_frames.jsonl", lanes)
    _write_jsonl(par / "corridor_frames.jsonl", [])
    # pred range = GT gap + offset (so after offset subtraction pred == GT); frame 2 has no risk row
    risk = [_risk(fids[0], t0, 30.0 + OFFSET), _risk(fids[1], t0 + 100_000_000, 10.0 + OFFSET)]
    _write_jsonl(par / "track_range_risk.jsonl", risk)
    return {"cap": cap, "runs": tmp_path / "runs", "out": tmp_path / "out", "fids": fids, "tmp": tmp_path}


def test_render_synthetic_episode(synth):
    mod = _load_script()
    rc = mod.main([
        "--capture", str(synth["cap"]), "--runs", str(synth["runs"]), "--episodes", EP,
        "--out", str(synth["out"]), "--rule", str(ROOT / "configs" / "risk" / "safe_gap_rule_v2.json"),
        "--range-offset-m", str(OFFSET), "--fps", "10",
    ])
    assert rc == 0
    ep_out = synth["out"] / EP
    assert (ep_out / "demo.mp4").stat().st_size > 0
    summary = json.loads((ep_out / "summary.json").read_text(encoding="utf-8"))
    assert summary["frames"] == 3
    assert "agreement_rate" in summary
    assert summary["agreement_rate"] == pytest.approx(1.0)
    assert summary["coverage"] == pytest.approx(2 / 3)
    assert summary["range_absrel_p50"] == pytest.approx(0.0, abs=1e-9)
    assert summary["run_dir"] is not None
    for still in ("still_first_too_close.png", "still_first_safe.png", "still_max_range_error.png"):
        img = cv2.imdecode(np.fromfile(str(ep_out / still), dtype=np.uint8), cv2.IMREAD_COLOR)
        assert img is not None and img.shape[1] >= 64 + mod.PANEL_W
    index = (synth["out"] / "index.md").read_text(encoding="utf-8")
    assert EP in index and "agreement_rate" in index


def test_fusion_rows_override_speed(synth):
    mod = _load_script()
    # fused speed 5 m/s => required 10 m; frame 1 gap 10 m -> SAFE (GT still TOO_CLOSE) -> disagreement
    fusion = synth["tmp"] / "fusion.jsonl"
    _write_jsonl(fusion, [{"episode": EP, "frame_id": fid, "fused_speed_mps_L0": 5.0} for fid in synth["fids"]])
    rc = mod.main([
        "--capture", str(synth["cap"]), "--runs", str(synth["runs"]), "--all",
        "--fusion-rows", str(fusion), "--out", str(synth["out"]),
    ])
    assert rc == 0
    summary = json.loads((synth["out"] / EP / "summary.json").read_text(encoding="utf-8"))
    assert summary["agreement_n"] == 2
    assert summary["agreement_rate"] == pytest.approx(0.5)


def test_help_runs():
    mod = _load_script()
    with pytest.raises(SystemExit) as ei:
        mod.main(["--help"])
    assert ei.value.code == 0
