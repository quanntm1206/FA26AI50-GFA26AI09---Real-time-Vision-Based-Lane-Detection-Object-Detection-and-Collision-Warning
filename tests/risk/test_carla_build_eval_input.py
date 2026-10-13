from __future__ import annotations

import gzip
import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "carla_build_eval_input",
    Path(__file__).resolve().parents[2] / "scripts/risk/carla_build_eval_input.py",
)
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def _frame(
    episode: str,
    idx: int,
    *,
    t_s: float,
    gt_gap_m: float,
    sim: float,
    timestamp_ns: int,
) -> dict:
    nnn = f"{idx:06d}"
    return {
        "episode": episode,
        "frame_file": f"frames/{episode}/{nnn}.jpg",
        "frame_id": f"{episode}_{nnn}",
        "t_s": t_s,
        "gt_speed_mps": 10.0,
        "gt_gap_m": gt_gap_m,
        "sim_gps_speed_mps_L0.5": sim,
        "sim_gps_sigma_mps": 0.2,
        "weather_adverse": False,
        "timestamp_ns": timestamp_ns,
    }


def _track(frame_id: str, range_m: float, timestamp_ns: int, track_id: str = "L1") -> dict:
    return {
        "frame_id": frame_id,
        "track_id": track_id,
        "timestamp_ns": timestamp_ns,
        "lane_relation": {"relation": "SAME_LANE"},
        "fused": {"stale": False, "range_longitudinal_m": range_m, "range_sigma_m": 0.3},
    }


def test_join_frames_tracks_and_missing(tmp_path: Path):
    frames = tmp_path / "frames.jsonl"
    tracks = tmp_path / "tracks.jsonl"
    with frames.open("w", encoding="utf-8") as f:
        f.write(json.dumps(_frame("ep0", 0, t_s=0.1, gt_gap_m=20.0, sim=9.5, timestamp_ns=100_000_000)) + "\n")
        f.write(json.dumps(_frame("ep0", 1, t_s=0.2, gt_gap_m=19.0, sim=9.6, timestamp_ns=200_000_000)) + "\n")
    with tracks.open("w", encoding="utf-8") as f:
        f.write(json.dumps(_track("ep0_000000", 18.0, 100_000_000)) + "\n")
        # no track for ep0_000001

    out = tmp_path / "episodes.jsonl"
    mod.main([
        "--frames", str(frames),
        "--tracks", str(tracks),
        "--lead-mode", "same_lane",
        "--latency", "0.5",
        "--out", str(out),
    ])
    rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 2
    assert rows[0]["pred_range_m"] == 18.0
    assert rows[0]["sim_gps_speed_mps"] == 9.5
    assert rows[1]["pred_range_m"] is None
    assert rows[1]["pred_range_sigma_m"] is None


def test_two_episode_runs_and_gz(tmp_path: Path):
    """Two tracks files (two perception --images runs) join on frame_id; .gz works."""
    frames = tmp_path / "frames.jsonl"
    with frames.open("w", encoding="utf-8") as f:
        f.write(json.dumps(_frame("epA", 0, t_s=0.1, gt_gap_m=30.0, sim=11.0, timestamp_ns=100_000_000)) + "\n")
        f.write(json.dumps(_frame("epB", 0, t_s=0.1, gt_gap_m=25.0, sim=12.0, timestamp_ns=100_000_000)) + "\n")

    tracks_a = tmp_path / "run_a" / "track_range_risk.jsonl"
    tracks_a.parent.mkdir(parents=True)
    tracks_a.write_text(
        json.dumps(_track("epA_000000", 28.0, 100_000_000, track_id="A1")) + "\n",
        encoding="utf-8",
    )

    tracks_b = tmp_path / "run_b" / "track_range_risk.jsonl.gz"
    tracks_b.parent.mkdir(parents=True)
    with gzip.open(tracks_b, "wt", encoding="utf-8") as gz:
        gz.write(json.dumps(_track("epB_000000", 24.0, 100_000_000, track_id="B1")) + "\n")

    out = tmp_path / "episodes.jsonl"
    mod.main([
        "--frames", str(frames),
        "--tracks", str(tracks_a),
        "--tracks", str(tracks_b),
        "--lead-mode", "same_lane",
        "--latency", "0.5",
        "--out", str(out),
    ])
    rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 2
    assert rows[0]["episode"] == "epA"
    assert rows[0]["pred_range_m"] == 28.0
    assert rows[1]["episode"] == "epB"
    assert rows[1]["pred_range_m"] == 24.0


def test_runs_root_discovers_gz(tmp_path: Path):
    frames = tmp_path / "frames.jsonl"
    frames.write_text(
        json.dumps(_frame("epC", 0, t_s=0.05, gt_gap_m=15.0, sim=8.0, timestamp_ns=50_000_000)) + "\n",
        encoding="utf-8",
    )
    run = tmp_path / "runs" / "epC_run"
    run.mkdir(parents=True)
    tracks = run / "track_range_risk.jsonl.gz"
    with gzip.open(tracks, "wt", encoding="utf-8") as gz:
        gz.write(json.dumps(_track("epC_000000", 14.5, 50_000_000)) + "\n")

    out = tmp_path / "episodes.jsonl"
    mod.main([
        "--frames", str(frames),
        "--runs-root", str(tmp_path / "runs"),
        "--out", str(out),
    ])
    rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 1
    assert rows[0]["pred_range_m"] == 14.5


def test_duplicate_frame_id_across_tracks_errors(tmp_path: Path):
    frames = tmp_path / "frames.jsonl"
    frames.write_text(
        json.dumps(_frame("ep0", 0, t_s=0.1, gt_gap_m=20.0, sim=9.0, timestamp_ns=100_000_000)) + "\n",
        encoding="utf-8",
    )
    t1 = tmp_path / "t1.jsonl"
    t2 = tmp_path / "t2.jsonl"
    line = json.dumps(_track("ep0_000000", 18.0, 100_000_000)) + "\n"
    t1.write_text(line, encoding="utf-8")
    t2.write_text(line, encoding="utf-8")
    out = tmp_path / "episodes.jsonl"
    with pytest.raises(SystemExit, match="duplicate frame_id"):
        mod.main([
            "--frames", str(frames),
            "--tracks", str(t1),
            "--tracks", str(t2),
            "--out", str(out),
        ])


def test_refuses_overwrite(tmp_path: Path):
    frames = tmp_path / "frames.jsonl"
    tracks = tmp_path / "tracks.jsonl"
    frames.write_text("{}\n", encoding="utf-8")
    tracks.write_text("", encoding="utf-8")
    out = tmp_path / "episodes.jsonl"
    mod.main(["--frames", str(frames), "--tracks", str(tracks), "--out", str(out)])
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        mod.main(["--frames", str(frames), "--tracks", str(tracks), "--out", str(out)])


def test_runtime_clock_and_range_offset():
    import importlib.util
    from pathlib import Path as _P
    spec = importlib.util.spec_from_file_location("cbei", _P(__file__).resolve().parents[2] / "scripts/risk/carla_build_eval_input.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    frames = [{"frame_id": "ep_000000", "episode": "ep", "t_s": 3.0, "gt_speed_mps": 10.0, "gt_gap_m": 15.0,
               "sim_gps_speed_mps": 10.0, "sim_gps_sigma_mps": 0.1, "weather_adverse": False}]
    rec = {"frame_id": "ep_000000", "timestamp_ns": 987_000_000_000, "lane_relation": {"relation": "SAME_LANE"},
           "fused": {"stale": False, "range_longitudinal_m": 17.0, "range_sigma_m": 1.0}}
    rows = m.build_episodes(frames, {"ep_000000": [rec]}, {}, "same_lane", 0.5, range_offset_m=1.625)
    assert abs(rows[0]["pred_range_m"] - 15.375) < 1e-9


def test_requested_latency_column_wins():
    import importlib.util
    from pathlib import Path as _P
    spec = importlib.util.spec_from_file_location("cbei2", _P(__file__).resolve().parents[2] / "scripts/risk/carla_build_eval_input.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    fr = {"frame_id": "e_000000", "episode": "e", "t_s": 1.0, "gt_speed_mps": 10.0, "gt_gap_m": 20.0, "sim_gps_speed_mps": 9.0,
          "sim_gps_speed_mps_L0": 10.0, "sim_gps_speed_mps_L1": 8.0, "sim_gps_sigma_mps": 0.1, "weather_adverse": False}
    assert m.build_episodes([fr], {}, {}, "same_lane", 0.0)[0]["sim_gps_speed_mps"] == 10.0
    assert m.build_episodes([fr], {}, {}, "same_lane", 1.0)[0]["sim_gps_speed_mps"] == 8.0
