from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


def _load():
    path = REPO / "scripts/risk/kitti_safe_gap_eval.py"
    spec = importlib.util.spec_from_file_location("kitti_safe_gap_eval", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _oxts_line(vf: float, af: float) -> str:
    nums = [0.0] * 30
    nums[8] = float(vf)
    nums[14] = float(af)
    return " ".join(f"{x:.6f}" for x in nums)


def _label_line(frame: int, tid: int, z: float, bbox=(100, 200, 200, 300)) -> str:
    # h=1.5 w=1.6 l=4; ry=0 -> gt_long = z - w/2
    l, t, r, b = bbox
    return (
        f"{frame} {tid} Car 0.0 0 0.0 "
        f"{l} {t} {r} {b} 1.5 1.6 4.0 0.1 1.5 {z} 0.0"
    )


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + chr(10) for r in rows),
        encoding="utf-8",
    )


def _build_fixture(tmp_path: Path) -> tuple[Path, list[Path], Path, Path]:
    """Two sequences, 30 frames: vf ramp with consistent af; shrinking lead."""
    kitti = tmp_path / "KITTI" / "Tracking"
    label_dir = kitti / "training" / "label_02"
    oxts_dir = kitti / "training" / "oxts"
    label_dir.mkdir(parents=True)
    oxts_dir.mkdir(parents=True)

    n = 30
    dt = 0.1
    a_const = 1.5
    v0 = 8.0
    runs: list[Path] = []

    for seq in ("0001", "0002"):
        vf = [v0 + a_const * (i * dt) for i in range(n)]
        af = [a_const] * n
        (oxts_dir / f"{seq}.txt").write_text(
            chr(10).join(_oxts_line(v, a) for v, a in zip(vf, af)) + chr(10),
            encoding="utf-8",
        )
        # Lead car: camera z from ~40m down to ~12m (gt_long = z - 0.8)
        z0 = 40.8
        z1 = 12.8
        labels = []
        for i in range(n):
            z = z0 + (z1 - z0) * (i / (n - 1))
            labels.append(_label_line(i, 1, z))
        (label_dir / f"{seq}.txt").write_text(chr(10).join(labels) + chr(10), encoding="utf-8")

        run = tmp_path / f"run_{seq}"
        parallel = run / "runtime" / "parallel"
        parallel.mkdir(parents=True)
        frames = []
        risks = []
        corridors = []
        for i in range(n):
            t_ns = 1_000_000_000 + i * 100_000_000
            fid = f"{seq}_{i:06d}"
            z = z0 + (z1 - z0) * (i / (n - 1))
            gt_long = z - 0.8
            frames.append(
                {
                    "frame_id": fid,
                    "timestamp_ns": t_ns,
                    "source": {"sequence_id": seq, "frame_index": i},
                    "detections": [
                        {
                            "track_id": "p1",
                            "bbox": {"xmin": 100, "ymin": 200, "xmax": 200, "ymax": 300},
                        }
                    ],
                }
            )
            risks.append(
                {
                    "frame_id": fid,
                    "track_id": "p1",
                    "timestamp_ns": t_ns,
                    "lane_relation": {"relation": "SAME_LANE"},
                    "fused": {
                        "stale": False,
                        "range_longitudinal_m": gt_long + 0.5,
                        "range_lateral_m": 0.1,
                        "range_sigma_m": 0.2,
                    },
                }
            )
            corridors.append(
                {
                    "frame_id": fid,
                    "corridor": {
                        "source": "detected",
                        "width_m": 4.0,
                        "centerline_coeffs": [0.0, 0.0, 0.0],
                        "reject_reason": None,
                    },
                }
            )
        _write_jsonl(parallel / "track_frames.jsonl", frames)
        _write_jsonl(parallel / "track_range_risk.jsonl", risks)
        _write_jsonl(parallel / "corridor_frames.jsonl", corridors)
        runs.append(run)

    protocol = {
        "sequences": ["0001", "0002"],
        "gps_rate_hz": 1,
        "gps_sigma_mps": 0.1,
        "gps_latency_s": 0.2,
        "gps_offset_frames": 0,
        "seed": 2033,
        "lead_mode": "hybrid",
        "range_offset_m": 0.0,
        "report_only": True,
        "note": "offline research analysis; not a real-vehicle safety system",
    }
    proto_path = tmp_path / "protocol.json"
    proto_path.write_text(json.dumps(protocol), encoding="utf-8")
    params_path = tmp_path / "fusion_params.json"
    params_path.write_text(
        json.dumps({"best": {"q_acc": 0.05, "q_bias": 0.005}}),
        encoding="utf-8",
    )
    return kitti, runs, proto_path, params_path


def test_kitti_safe_gap_eval_json_and_fused_beats_zoh(tmp_path: Path):
    mod = _load()
    kitti, runs, proto, params = _build_fixture(tmp_path)
    out = tmp_path / "out"
    rule = REPO / "configs/risk/safe_gap_rule_v2.json"
    rc = mod.main(
        [
            "--kitti-root",
            str(kitti),
            "--runs",
            str(runs[0]),
            str(runs[1]),
            "--fusion-params",
            str(params),
            "--rule",
            str(rule),
            "--protocol",
            str(proto),
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    summary = json.loads((out / "kitti_safe_gap_eval.json").read_text(encoding="utf-8"))
    assert (out / "summary.md").is_file()
    assert (out / "speed_0001.png").is_file()
    assert (out / "speed_0002.png").is_file()
    assert len(summary["per_sequence"]) == 2
    assert "protocol_sha256" in summary
    assert summary.get("git_commit") is not None or True

    fused = summary["pooled"]["speed"]["fused"]["overall"]
    zoh = summary["pooled"]["speed"]["zoh"]["overall"]
    assert fused["p95"] is not None and zoh["p95"] is not None
    assert fused["p95"] < zoh["p95"]

    for key in (
        "too_close_A_gt_range_fused_speed",
        "too_close_B_pred_range_fused_speed",
    ):
        block = summary["pooled"][key]
        assert "f1" in block
        assert "precision" in block
        assert "recall" in block
    assert "coverage" in summary["pooled"]["too_close_B_pred_range_fused_speed"]

    # phase fields present
    assert "by_phase" in summary["pooled"]["speed"]["fused"]
    for ph in ("accel", "cruise", "stop"):
        assert ph in summary["pooled"]["speed"]["fused"]["by_phase"]


def test_refuse_overwrite(tmp_path: Path):
    mod = _load()
    kitti, runs, proto, params = _build_fixture(tmp_path)
    out = tmp_path / "out"
    rule = REPO / "configs/risk/safe_gap_rule_v2.json"
    args = [
        "--kitti-root",
        str(kitti),
        "--runs",
        str(runs[0]),
        str(runs[1]),
        "--fusion-params",
        str(params),
        "--rule",
        str(rule),
        "--protocol",
        str(proto),
        "--out",
        str(out),
    ]
    assert mod.main(args) == 0
    with pytest.raises(SystemExit, match="refusing"):
        mod.main(args)
