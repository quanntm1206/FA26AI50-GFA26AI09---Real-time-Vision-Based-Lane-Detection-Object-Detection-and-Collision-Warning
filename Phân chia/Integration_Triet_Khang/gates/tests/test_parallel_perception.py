"""Tests for runtime/parallel_perception.py (fake backends only)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

GATES = Path(__file__).resolve().parents[1]
PKG = GATES.parent
RUNTIME = PKG / "runtime"
REPO = PKG.parents[1]
sys.path[:0] = [
    str(REPO),
    str(REPO / "src"),
    str(REPO / "object_rv2" / "parallel_pipeline"),
    str(PKG / "machine"),
    str(RUNTIME),
    str(GATES),
]

import parallel_perception as PP  # noqa: E402
import parallel_runner as PR  # noqa: E402
from checks import int_02  # noqa: E402


def _write_png(path: Path, bgr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", bgr)
    assert ok
    buf.tofile(str(path))


def _mk_images(tmp: Path, n: int = 4, seq: str = "seq") -> Path:
    d = tmp / seq
    d.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        img = np.zeros((64, 96, 3), dtype=np.uint8)
        img[:, :, 1] = 40 + i * 10
        _write_png(d / f"{i:06d}.png", img)
    return d


def _track_row(frame_id: str, ts: int, index: int) -> dict:
    return {
        "schema": "track-frame-v1",
        "frame_id": frame_id,
        "timestamp_ns": int(ts),
        "image_wh": [96, 64],
        "source": {"sequence_id": "seq", "frame_index": index},
        "model": {
            "model_id": "yolov10s",
            "task": "detect",
            "weights_sha256": "ab" * 32,
            "tracker": "bytetrack",
            "tracker_config_sha256": "cd" * 32,
        },
        "detections": [
            {
                "track_id": "1",
                "class_id": 2,
                "label": "car",
                "broad_class": "car",
                "confidence": 0.9,
                "bbox_xyxy_px": [10.0, 10.0, 40.0, 40.0],
                "contact_point_px": [25.0, 40.0],
                "truncated": False,
                "mask": None,
                "mask_source": "none",
            }
        ],
        "timing_ms": {"preprocess": 0.1, "inference": 1.0, "postprocess": 0.1, "tracking": 0.1},
    }


def _lane_row(frame_id: str, ts: int) -> dict:
    return {
        "schema": "lane-frame-v1",
        "frame_id": frame_id,
        "timestamp_ns": int(ts),
        "image_wh": [96, 64],
        "model": {
            "model_id": "clrnet-r18",
            "role": "desktop_accuracy",
            "onnx_sha256": "a" * 64,
            "provider": "CPUExecutionProvider",
            "fallback_reason": None,
        },
        "status": "ok",
        "lanes": [
            {
                "lane_index": 0,
                "ego_side": "ego_left",
                "confidence": 0.9,
                "points_px": [[20.0, 60.0], [22.0, 50.0], [24.0, 40.0]],
            },
            {
                "lane_index": 1,
                "ego_side": "ego_right",
                "confidence": 0.9,
                "points_px": [[70.0, 60.0], [68.0, 50.0], [66.0, 40.0]],
            },
        ],
        "domain_note": "test",
        "timing_ms": {"preprocess": 0.1, "inference": 1.0, "postprocess": 0.1},
    }


def _risk_row(frame_id: str, ts: int) -> dict:
    cue = {"value_m": 20.0, "sigma_m": 1.0, "reason_codes": []}
    return {
        "schema": "track-range-risk-v1",
        "frame_id": frame_id,
        "timestamp_ns": int(ts),
        "track_id": "1",
        "broad_class": "car",
        "depth_age_ms": 10.0,
        "cues": {
            "mask_median": cue,
            "box_core_median": cue,
            "box_full_median": cue,
            "size": cue,
            "ground_contact": cue,
        },
        "fused": {
            "range_longitudinal_m": 20.0,
            "range_sigma_m": 0.7,
            "range_lateral_m": 0.3,
            "valid_cues": ["mask_median", "size"],
            "stale": False,
            "reason_codes": [],
        },
        "temporal": {"range_m": 20.0, "range_rate_mps": -1.0, "sigma_m": 0.6},
        "ttc": {
            "ttc_seconds": 2.0,
            "relative_speed_mps": 10.0,
            "method": "linear_regression",
            "history_len": 2,
            "reason": "ok",
        },
        "lane_relation": {
            "relation": "SAME_LANE",
            "lane_model_id": "clrnet-r18",
            "lane_age_ms": 5.0,
            "reason_codes": [],
        },
        "risk": {
            "level": "caution",
            "in_ego_path": True,
            "presentation": "OFF",
            "reason_codes": [],
        },
    }



def _install_fakes(monkeypatch):
    def fake_build(args, sequence_id, id_map, tracker_tmpdir):
        backends = []

        def obj_infer(fr: PR.Frame):
            fid = id_map[fr.frame_id]
            return _track_row(fid, int(fr.timestamp_ns), fr.frame_id)

        b_obj = PR.Backend("object", lambda img: None)
        b_obj.info = {"model_id": "yolov10s", "weights_sha256": "ab" * 32, "provider": "fake"}
        b_obj._infer_frame = obj_infer
        backends.append(b_obj)

        def lane_infer(fr: PR.Frame):
            fid = id_map[fr.frame_id]
            row = _lane_row(fid, int(fr.timestamp_ns))
            return {"lane_row": row, "lane_ground": {"frame_id": fid, "valid": False, "reason": "test"}}

        b_lane = PR.Backend("lane", lambda img: None)
        b_lane.info = {
            "model_id": "clrnet-r18",
            "onnx_sha256": "a" * 64,
            "provider": "CPUExecutionProvider",
            "fallback_reason": None,
        }
        b_lane._infer_frame = lane_infer
        backends.append(b_lane)

        if not getattr(args, "no_depth", False):
            def depth_infer(fr: PR.Frame):
                fid = id_map[fr.frame_id]
                return {
                    "map": np.ones((8, 12), dtype=np.float32),
                    "input_wh": [12, 8],
                    "frame_wh": [96, 64],
                    "frame_id": fid,
                }

            b_depth = PR.Backend("depth", lambda img: None)
            b_depth.info = {"model_id": "fake-depth", "provider": "cpu", "dtype": "float32"}
            b_depth._infer_frame = depth_infer
            backends.append(b_depth)

        det_meta = {"model_id": "yolov10s", "weights_sha256": "ab" * 32, "provider": "fake"}
        return backends, None, "detect", det_meta, None, dict(b_lane.info), None, None

    monkeypatch.setattr(PP, "_build_backends", fake_build)


def test_object_every_n_rejected(tmp_path: Path, monkeypatch):
    imgs = _mk_images(tmp_path, 2)
    _install_fakes(monkeypatch)
    out = tmp_path / "out"
    rc = PP._run_cli(
        [
            "--images", str(imgs), "--out-dir", str(out),
            "--det-result", str(tmp_path / "d.json"),
            "--lane-roles", str(tmp_path / "r.json"),
            "--no-depth", "--every", "object=2", "--warmup", "0",
        ]
    )
    assert rc == 2
    assert not out.exists()


def test_shared_ids_lane_every_and_report(tmp_path: Path, monkeypatch):
    imgs = _mk_images(tmp_path, 4)
    _install_fakes(monkeypatch)
    out = tmp_path / "out"
    rc = PP._run_cli(
        [
            "--images", str(imgs), "--out-dir", str(out),
            "--det-result", str(tmp_path / "d.json"),
            "--lane-roles", str(tmp_path / "r.json"),
            "--every", "lane=2", "depth=2",
            "--warmup", "0",
        ]
    )
    assert rc == 0
    tracks = [json.loads(l) for l in (out / "parallel" / "track_frames.jsonl").read_text().splitlines() if l]
    lanes = [json.loads(l) for l in (out / "parallel" / "lane_frames.jsonl").read_text().splitlines() if l]
    assert len(tracks) == 4
    assert [t["frame_id"] for t in tracks] == [f"seq_{i:06d}" for i in range(4)]
    # lane every=2 -> frames 0,2 only
    assert [l["frame_id"] for l in lanes] == ["seq_000000", "seq_000002"]
    assert tracks[0]["timestamp_ns"] == lanes[0]["timestamp_ns"]
    report = json.loads((out / "parallel" / "report.json").read_text(encoding="utf-8"))
    assert report["schema"] == "object-rv2-parallel-v3"
    assert "parallel" in report["runs"]
    assert set(report["models"]) >= {"object", "lane", "depth"}
    assert "gpu_name" in report
    assert report["latency_result"] in {"FINAL", "PROVISIONAL"}
    if report["gpu_name"] and "4060" in report["gpu_name"]:
        assert report["latency_result"] == "FINAL"
    else:
        assert report["latency_result"] == "PROVISIONAL"
    assert report["runs"]["parallel"]["dropped_frames"] == 0
    assert report["runs"]["parallel"]["offered_frames"] == 4
    man = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    assert man["schema"] == "perception-run-v1"
    assert man["mode"] == "parallel"
    assert man["every"] == {"lane": 2, "depth": 2}


def _GOOD_HOOK_SRC() -> str:
    return chr(10).join([
        'def hook(frame, track_row, lane_row, lane_ground, depth, ages_ms):',
        "    cue = {'value_m': 20.0, 'sigma_m': 1.0, 'reason_codes': []}",
        '    return [{',
        "        'schema': 'track-range-risk-v1',",
        "        'frame_id': frame['frame_id'],",
        "        'timestamp_ns': int(frame['timestamp_ns']),",
        "        'track_id': '1',",
        "        'broad_class': 'car',",
        "        'depth_age_ms': 10.0,",
        "        'cues': {'mask_median': cue, 'box_core_median': cue, 'box_full_median': cue, 'size': cue, 'ground_contact': cue},",
        "        'fused': {'range_longitudinal_m': 20.0, 'range_sigma_m': 0.7, 'range_lateral_m': 0.3, 'valid_cues': ['mask_median', 'size'], 'stale': False, 'reason_codes': []},",
        "        'temporal': {'range_m': 20.0, 'range_rate_mps': -1.0, 'sigma_m': 0.6},",
        "        'ttc': {'ttc_seconds': 2.0, 'relative_speed_mps': 10.0, 'method': 'linear_regression', 'history_len': 2, 'reason': 'ok'},",
        "        'lane_relation': {'relation': 'SAME_LANE', 'lane_model_id': 'clrnet-r18', 'lane_age_ms': 5.0, 'reason_codes': []},",
        "        'risk': {'level': 'caution', 'in_ego_path': True, 'presentation': 'OFF', 'reason_codes': []},",
        '    }]',
    ])


def test_fusion_hook_rows_and_int02(tmp_path: Path, monkeypatch):
    imgs = _mk_images(tmp_path, 3)
    _install_fakes(monkeypatch)
    (tmp_path / 'good_hook.py').write_text(_GOOD_HOOK_SRC() + chr(10), encoding='utf-8')
    sys.path.insert(0, str(tmp_path))
    out = tmp_path / 'out_ok'
    rc = PP._run_cli([
        '--images', str(imgs), '--out-dir', str(out),
        '--det-result', str(tmp_path / 'd.json'),
        '--lane-roles', str(tmp_path / 'r.json'),
        '--no-depth', '--warmup', '0', '--fusion-hook', 'good_hook:hook',
    ])
    assert rc == 0
    risks = [json.loads(l) for l in (out / 'parallel' / 'track_range_risk.jsonl').read_text().splitlines() if l]
    assert len(risks) == 3
    result = int_02(out, 'integration')
    assert result.status == 'PASS', result.details


def test_fusion_hook_error_continues(tmp_path: Path, monkeypatch, capsys):
    imgs = _mk_images(tmp_path, 3)
    _install_fakes(monkeypatch)
    pkg = tmp_path / 'badpkg'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('', encoding='utf-8')
    (pkg / 'hookmod.py').write_text(
        'def hook(frame, track_row, lane_row, lane_ground, depth, ages_ms):' + chr(10) +
        "    raise RuntimeError('boom')" + chr(10),
        encoding='utf-8',
    )
    sys.path.insert(0, str(tmp_path))
    out = tmp_path / 'out_err'
    rc = PP._run_cli([
        '--images', str(imgs), '--out-dir', str(out),
        '--det-result', str(tmp_path / 'd.json'),
        '--lane-roles', str(tmp_path / 'r.json'),
        '--no-depth', '--warmup', '0', '--fusion-hook', 'badpkg.hookmod:hook',
    ])
    assert rc == 0
    report = json.loads((out / 'parallel' / 'report.json').read_text(encoding='utf-8'))
    assert report['fusion_hook_errors'] == 3
    assert report['runs']['parallel']['reason_counts'].get('FUSION_HOOK_ERROR', 0) >= 1
    err = capsys.readouterr().err
    assert err.count('Traceback (most recent call last)') == 1
    assert 'RuntimeError: boom' in err


def test_warmup_calls_not_written(tmp_path: Path, monkeypatch):
    imgs = _mk_images(tmp_path, 3)
    counts = {"object": 0, "lane": 0}

    def fake_build(args, sequence_id, id_map, tracker_tmpdir):
        backends = []

        def obj_infer(fr: PR.Frame):
            counts["object"] += 1
            fid = id_map[fr.frame_id]
            return _track_row(fid, int(fr.timestamp_ns), fr.frame_id)

        b_obj = PR.Backend("object", lambda img: None)
        b_obj.info = {"model_id": "yolov10s", "weights_sha256": "ab" * 32, "provider": "fake"}
        b_obj._infer_frame = obj_infer
        backends.append(b_obj)

        def lane_infer(fr: PR.Frame):
            counts["lane"] += 1
            fid = id_map[fr.frame_id]
            row = _lane_row(fid, int(fr.timestamp_ns))
            return {"lane_row": row, "lane_ground": None}

        b_lane = PR.Backend("lane", lambda img: None)
        b_lane.info = {
            "model_id": "clrnet-r18",
            "onnx_sha256": "a" * 64,
            "provider": "CPUExecutionProvider",
            "fallback_reason": None,
        }
        b_lane._infer_frame = lane_infer
        backends.append(b_lane)
        det_meta = {"model_id": "yolov10s", "weights_sha256": "ab" * 32, "provider": "fake"}
        return backends, None, "detect", det_meta, None, dict(b_lane.info), None, None

    monkeypatch.setattr(PP, "_build_backends", fake_build)
    out = tmp_path / "out_warm"
    rc = PP._run_cli(
        [
            "--images", str(imgs), "--out-dir", str(out),
            "--det-result", str(tmp_path / "d.json"),
            "--lane-roles", str(tmp_path / "r.json"),
            "--no-depth", "--warmup", "3",
        ]
    )
    assert rc == 0
    assert counts["object"] == 3 + 3
    assert counts["lane"] == 3 + 3
    tracks = [json.loads(l) for l in (out / "parallel" / "track_frames.jsonl").read_text().splitlines() if l]
    lanes = [json.loads(l) for l in (out / "parallel" / "lane_frames.jsonl").read_text().splitlines() if l]
    assert len(tracks) == 3
    assert len(lanes) == 3
    assert [t["frame_id"] for t in tracks] == [f"seq_{i:06d}" for i in range(3)]


def test_live_max_inflight_drops_consistent_ids(tmp_path: Path, monkeypatch):
    import time

    imgs = _mk_images(tmp_path, 10)

    def fake_build(args, sequence_id, id_map, tracker_tmpdir):
        backends = []

        def obj_infer(fr: PR.Frame):
            time.sleep(0.05)
            fid = id_map[fr.frame_id]
            return _track_row(fid, int(fr.timestamp_ns), fr.frame_id)

        b_obj = PR.Backend("object", lambda img: None)
        b_obj.info = {"model_id": "yolov10s", "weights_sha256": "ab" * 32, "provider": "fake"}
        b_obj._infer_frame = obj_infer
        backends.append(b_obj)

        def lane_infer(fr: PR.Frame):
            fid = id_map[fr.frame_id]
            row = _lane_row(fid, int(fr.timestamp_ns))
            return {"lane_row": row, "lane_ground": None}

        b_lane = PR.Backend("lane", lambda img: None)
        b_lane.info = {
            "model_id": "clrnet-r18",
            "onnx_sha256": "a" * 64,
            "provider": "CPUExecutionProvider",
            "fallback_reason": None,
        }
        b_lane._infer_frame = lane_infer
        backends.append(b_lane)
        det_meta = {"model_id": "yolov10s", "weights_sha256": "ab" * 32, "provider": "fake"}
        return backends, None, "detect", det_meta, None, dict(b_lane.info), None, None

    monkeypatch.setattr(PP, "_build_backends", fake_build)
    out = tmp_path / "out_drop"
    rc = PP._run_cli(
        [
            "--images", str(imgs), "--out-dir", str(out),
            "--det-result", str(tmp_path / "d.json"),
            "--lane-roles", str(tmp_path / "r.json"),
            "--no-depth", "--warmup", "0",
            "--source-fps", "40", "--max-inflight", "2",
        ]
    )
    assert rc == 0
    report = json.loads((out / "parallel" / "report.json").read_text(encoding="utf-8"))
    dropped = report["runs"]["parallel"]["dropped_frames"]
    offered = report["runs"]["parallel"]["offered_frames"]
    assert report["max_inflight"] == 2
    assert dropped > 0
    tracks = [json.loads(l) for l in (out / "parallel" / "track_frames.jsonl").read_text().splitlines() if l]
    lanes = [json.loads(l) for l in (out / "parallel" / "lane_frames.jsonl").read_text().splitlines() if l]
    track_ids = [t["frame_id"] for t in tracks]
    lane_ids = [l["frame_id"] for l in lanes]
    assert track_ids == lane_ids
    assert offered == dropped + len(tracks)
    assert len(tracks) == report["runs"]["parallel"]["frames"]



def test_object_warmup_keeps_predictor_and_resets_state():
    """Warm-up runs the real object path; afterwards tracks/votes/pairings are cleared but the
    predictor (FP16 + tracker objects) is kept, so the first live frame does not stall."""
    calls = {"tracker_reset": 0, "vt_reset": 0, "tw_reset": 0, "infer": 0}

    class _Trk:
        def reset(self):
            calls["tracker_reset"] += 1

    class _Pred:
        trackers = [_Trk()]

    class _Model:
        predictor = _Pred()

    class _Stateful:
        def __init__(self, key):
            self.key = key

        def reset(self):
            calls[self.key] += 1

    model = _Model()
    b = PP.make_object_backend(
        model=model, tracker=Path("t.yaml"), model_meta={"task": "detect"}, vt=_Stateful("vt_reset"),
        conf=None, device="cpu", sequence_id="s", id_map={0: "s_000000"}, ts_map={},
        two_wheeler=_Stateful("tw_reset"),
    )

    def fake_infer(fr):
        calls["infer"] += 1

    b._infer_frame = fake_infer
    PP._warmup_backends([b], PR.Frame(0, 0, np.zeros((4, 4, 3), np.uint8)), 3, model=model)
    assert calls == {"tracker_reset": 1, "vt_reset": 1, "tw_reset": 1, "infer": 3}
    assert model.predictor is not None
