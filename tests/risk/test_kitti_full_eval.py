from __future__ import annotations

import gzip
import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


def _load():
    path = REPO / "scripts/risk/kitti_full_eval.py"
    spec = importlib.util.spec_from_file_location("kitti_full_eval", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _oxts_line(vf: float, af: float) -> str:
    nums = [0.0] * 30
    nums[8] = float(vf)
    nums[14] = float(af)
    return " ".join(f"{x:.6f}" for x in nums)


def _label_line(frame: int, tid: int, z: float, bbox=(100, 200, 200, 300), typ="Car") -> str:
    l, t, r, b = bbox
    return (
        f"{frame} {tid} {typ} 0.0 0 0.0 "
        f"{l} {t} {r} {b} 1.5 1.6 4.0 0.1 1.5 {z} 0.0"
    )


def _write_jsonl(path: Path, rows: list[dict], gz: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(r, ensure_ascii=False) + chr(10) for r in rows)
    if gz:
        with gzip.open(path, "wt", encoding="utf-8") as f:
            f.write(payload)
    else:
        path.write_text(payload, encoding="utf-8")


def test_gt_ttc_regression_closing():
    mod = _load()
    # Constant closing speed 2 m/s: range = 20 - 2*t, t=i*0.1
    # At idx=9 (window 10 frames 0..9): range[9]=20-1.8=18.2; TTC=18.2/2=9.1
    ranges = {i: 20.0 - 2.0 * (i * 0.1) for i in range(0, 12)}
    ttc, closing = mod.gt_ttc_from_ranges(ranges, 9, dt=0.1, window=10)
    assert closing == pytest.approx(2.0, rel=1e-3)
    assert ttc == pytest.approx(18.2 / 2.0, rel=1e-3)

    # Opening (positive slope) -> no TTC
    open_ranges = {i: 10.0 + 1.0 * (i * 0.1) for i in range(0, 12)}
    ttc2, closing2 = mod.gt_ttc_from_ranges(open_ranges, 9, dt=0.1, window=10)
    assert ttc2 is None
    assert closing2 is not None and closing2 < 0


def test_gate_evaluation_go_nogo():
    mod = _load()
    protocol = json.loads(
        (REPO / "configs/risk/kitti_full_protocol_v1.json").read_text(encoding="utf-8")
    )
    good = {
        "G-K1_object_range": {"absrel_p50": 0.05},
        "G-K2_lead_coverage": {"coverage": 0.9},
        "G-K3_lead_range": {"absrel_p50": 0.05},
        "G-K4_speed": {"fused_abs_err_p95_kmh": 1.0},
        "G-K5_too_close": {"f1": 0.9},
        "G-K6_ttc": {"rel_err_p50": 0.1},
    }
    gates = mod.evaluate_gates(good, protocol)
    assert gates["overall"] == "GO"
    assert gates["G-K1_object_range_absrel_p50"]["pass"] is True

    bad = dict(good)
    bad["G-K1_object_range"] = {"absrel_p50": 0.5}
    gates_bad = mod.evaluate_gates(bad, protocol)
    assert gates_bad["overall"] == "NO-GO"
    assert gates_bad["G-K1_object_range_absrel_p50"]["pass"] is False


def test_per_cue_aggregation():
    mod = _load()
    raw = mod.empty_raw()
    # One matched object; fused + size present; ground_contact missing
    raw["object_matched"] = 1
    raw["object_eligible"] = 1
    raw["object_absrels"].append(0.1)
    raw["cue_available"]["fused"] = 1
    raw["cue_absrels"]["fused"].append(0.1)
    raw["cue_available"]["size"] = 1
    raw["cue_absrels"]["size"].append(0.2)
    # ground_contact intentionally 0 available
    summary = mod.summarise_raw(raw)
    cues = summary["G-K1_object_range"]["by_cue"]
    assert cues["fused"]["coverage"] == pytest.approx(1.0)
    assert cues["fused"]["absrel_p50"] == pytest.approx(0.1)
    assert cues["size"]["absrel_p50"] == pytest.approx(0.2)
    assert cues["ground_contact"]["coverage"] == pytest.approx(0.0)
    assert cues["ground_contact"]["absrel_p50"] is None


def _build_fixture(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    """One clean_test seq (0001) + one seen (0013); enough frames for TTC window."""
    kitti = tmp_path / "KITTI" / "Tracking"
    label_dir = kitti / "training" / "label_02"
    oxts_dir = kitti / "training" / "oxts"
    label_dir.mkdir(parents=True)
    oxts_dir.mkdir(parents=True)

    n = 20
    dt = 0.1
    a_const = 0.5
    v0 = 10.0
    runs_root = tmp_path / "runs"
    runs_root.mkdir()

    protocol = json.loads(
        (REPO / "configs/risk/kitti_full_protocol_v1.json").read_text(encoding="utf-8")
    )
    # Keep protocol splits but only populate 0001 and 0013
    proto_path = tmp_path / "protocol.json"
    proto_path.write_text(json.dumps(protocol), encoding="utf-8")
    params_path = tmp_path / "fusion_params.json"
    params_path.write_text(
        json.dumps({"best": {"q_acc": 0.05, "q_bias": 0.005}}),
        encoding="utf-8",
    )

    for seq in ("0001", "0013"):
        vf = [v0 + a_const * (i * dt) for i in range(n)]
        af = [a_const] * n
        (oxts_dir / f"{seq}.txt").write_text(
            chr(10).join(_oxts_line(v, a) for v, a in zip(vf, af)) + chr(10),
            encoding="utf-8",
        )
        # Closing lead: z from 30.8 -> 12.8 over n frames (gt_long = z - 0.8)
        z0, z1 = 30.8, 12.8
        labels = []
        for i in range(n):
            z = z0 + (z1 - z0) * (i / (n - 1))
            labels.append(_label_line(i, 1, z))
        (label_dir / f"{seq}.txt").write_text(chr(10).join(labels) + chr(10), encoding="utf-8")

        run = runs_root / f"demo_par_{seq}_kitti21"
        parallel = run / "runtime" / "parallel"
        parallel.mkdir(parents=True)
        frames, risks, corridors, lanes = [], [], [], []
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
                    "cues": {
                        "size": {"value_m": gt_long + 0.4},
                        "ground_contact": {"value_m": gt_long + 0.3},
                        "box_core_median": {"value_m": gt_long + 0.2},
                        "mask_median": {"value_m": gt_long + 0.1},
                    },
                    "fused": {
                        "stale": False,
                        "range_longitudinal_m": gt_long + 0.5,
                        "range_lateral_m": 0.1,
                        "range_sigma_m": 0.2,
                    },
                    "ttc": {"ttc_seconds": max(0.5, gt_long / 2.0)},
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
            lanes.append(
                {
                    "frame_id": fid,
                    "lanes": {
                        "ego": {
                            "left": [[100, 300], [100, 100]],
                            "right": [[200, 300], [200, 100]],
                        }
                    },
                }
            )
        _write_jsonl(parallel / "track_frames.jsonl", frames)
        _write_jsonl(parallel / "track_range_risk.jsonl.gz", risks, gz=True)
        _write_jsonl(parallel / "corridor_frames.jsonl", corridors)
        _write_jsonl(parallel / "lane_frames.jsonl", lanes)

    return kitti, runs_root, proto_path, params_path


def test_full_eval_end_to_end(tmp_path: Path):
    mod = _load()
    kitti, runs_root, proto, params = _build_fixture(tmp_path)
    out = tmp_path / "out"
    rule = REPO / "configs/risk/safe_gap_rule_v2.json"
    rc = mod.main(
        [
            "--kitti-root",
            str(kitti),
            "--runs-root",
            str(runs_root),
            "--protocol",
            str(proto),
            "--fusion-params",
            str(params),
            "--rule",
            str(rule),
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    summary = json.loads((out / "kitti_full_eval.json").read_text(encoding="utf-8"))
    assert (out / "summary.md").is_file()
    for name in (
        "range_absrel_by_bin.png",
        "cue_absrel.png",
        "speed_err.png",
        "ttc_scatter.png",
    ):
        assert (out / name).is_file()
    assert "protocol_sha256" in summary
    assert "gates" in summary and "overall" in summary["gates"]
    assert "clean_test" in summary and "seen_report_only" in summary and "pooled" in summary
    cues = summary["pooled"]["metrics"]["G-K1_object_range"]["by_cue"]
    assert cues["fused"]["n"] > 0
    assert cues["size"]["absrel_p50"] is not None
    assert summary["pooled"]["metrics"]["G-K6_ttc"]["note"]


def test_discover_runs(tmp_path: Path):
    mod = _load()
    root = tmp_path / "runs"
    (root / "x_par_0002_kitti21").mkdir(parents=True)
    (root / "y_par_0010_kitti21").mkdir(parents=True)
    (root / "ignore_me").mkdir()
    found = mod.discover_runs(root)
    assert set(found) == {"0002", "0010"}
