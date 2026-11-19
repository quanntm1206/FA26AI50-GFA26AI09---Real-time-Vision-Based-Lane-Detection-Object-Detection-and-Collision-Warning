"""Tests for ego-corridor wiring in sequential/parallel runtimes (fakes only)."""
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
MACHINE = PKG / "machine"
REPO = PKG.parents[1]
sys.path[:0] = [
    str(REPO),
    str(REPO / "src"),
    str(REPO / "object_rv2" / "parallel_pipeline"),
    str(MACHINE),
    str(RUNTIME),
    str(GATES),
]

import corridor_frames_check as CFC  # noqa: E402
import ego_corridor as EC  # noqa: E402
import parallel_perception as PP  # noqa: E402
import parallel_runner as PRUN  # noqa: E402
import perception_runtime as PR  # noqa: E402
import track_tools as T  # noqa: E402
from adas_baselines.lane.intrusion import CameraProfile  # noqa: E402


W, H = 1280, 720

def _profile_doc() -> dict:
    return {
        "schema": "camera-profile-v1",
        "camera_id": "test",
        "image_width": W,
        "image_height": H,
        "fx": 1000.0,
        "fy": 1000.0,
        "cx": 640.0,
        "cy": 360.0,
        "distortion_coefficients": [0.0, 0.0, 0.0, 0.0, 0.0],
        "camera_height_m": 1.5,
        "camera_pitch_deg": 0.0,
        "camera_yaw_deg": 0.0,
        "camera_roll_deg": 0.0,
        "camera_offset_from_vehicle_center_m": 0.0,
        "calibration_method": "unit-test",
        "calibration_error": 0.0,
        "calibration_valid": True,
        "source": "unit-test",
    }

def _profile() -> CameraProfile:
    d = _profile_doc()
    return CameraProfile(
        camera_id=d["camera_id"],
        image_width=d["image_width"],
        image_height=d["image_height"],
        fx=d["fx"], fy=d["fy"], cx=d["cx"], cy=d["cy"],
        distortion_coefficients=tuple(d["distortion_coefficients"]),
        camera_height_m=d["camera_height_m"],
        camera_pitch_deg=d["camera_pitch_deg"],
        camera_yaw_deg=d["camera_yaw_deg"],
        camera_roll_deg=d["camera_roll_deg"],
        camera_offset_from_vehicle_center_m=d["camera_offset_from_vehicle_center_m"],
        calibration_method=d["calibration_method"],
        calibration_error=d["calibration_error"],
    )

def _write_png(path: Path, bgr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", bgr)
    assert ok
    buf.tofile(str(path))

def _synth_images(root: Path, n: int = 3) -> Path:
    img_dir = root / "cam"
    img_dir.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        bgr = np.zeros((H, W, 3), dtype=np.uint8)
        bgr[:] = (30, 40, 50)
        _write_png(img_dir / f"f{i:03d}.png", bgr)
    return img_dir

def _det_result(tmp: Path, model_id: str = "yolov10s") -> Path:
    import hashlib
    weights = tmp / f"{model_id}_best.pt"
    weights.write_bytes(b"fake-weights")
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    doc = {"model": model_id, "best_pt": {"path": str(weights), "sha256": digest}}
    p = tmp / f"result_{model_id}_seed17.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    return p

def _roles(tmp: Path) -> Path:
    doc = {
        "schema": "quan-lane-roles-for-integration-v1",
        "fallback_policy": {"activate": "test", "fail_closed": "test"},
        "roles": {
            "desktop_accuracy": {"model_id": "clrnet-r18", "onnx": str(tmp / "missing-clr.onnx"), "onnx_sha256": "a" * 64},
            "fallback": {"model_id": "ufld-r18", "onnx": str(tmp / "missing-ufld.onnx"), "onnx_sha256": "b" * 64},
        },
    }
    p = tmp / "lane_roles.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    return p

def _camera_json(tmp: Path) -> Path:
    p = tmp / "camera.json"
    p.write_text(json.dumps(_profile_doc()), encoding="utf-8")
    return p

def _xs(n: int = 15) -> list[float]:
    return list(np.linspace(5.0, 40.0, n))

def _ground_to_px_polyline(y_m: float, profile: CameraProfile) -> list[list[float]]:
    pts = EC.ground_to_image([[x, y_m] for x in _xs()], profile)
    return sorted(pts, key=lambda p: -p[1])

def _det_box_at(x_m: float, y_m: float, profile: CameraProfile, *, track_id: float, half_w: float = 0.9, height_m: float = 1.5):
    cp = EC.ground_to_image([[x_m, y_m]], profile)[0]
    bl = EC.ground_to_image([[x_m, y_m - half_w]], profile)[0]
    br = EC.ground_to_image([[x_m, y_m + half_w]], profile)[0]
    u1, u2 = sorted([bl[0], br[0]])
    v = cp[1]
    box_h = float(profile.fy) * float(height_m) / float(x_m)
    return [u1, v - box_h, u2, v], float(track_id)

class _Boxes:
    def __init__(self, boxes, confs, clss, ids):
        self.xyxy = np.asarray(boxes, dtype=np.float64)
        self.conf = np.asarray(confs, dtype=np.float64)
        self.cls = np.asarray(clss, dtype=np.float64)
        self.id = np.asarray(ids, dtype=np.float64)

    def __len__(self):
        return len(self.xyxy)


class _Result:
    def __init__(self, boxes):
        self.boxes = boxes
        self.masks = None
        self.names = {2: "car"}
        self.speed = {"preprocess": 1.0, "inference": 5.0, "postprocess": 1.0}


class FakeYOLO:
    include_outside = False

    def __init__(self, *a, **k):
        self.predictor = object()

    def track(self, img, **kwargs):
        profile = _profile()
        boxes, ids = [], []
        b, tid = _det_box_at(15.0, 0.0, profile, track_id=1.0)
        boxes.append(b)
        ids.append(tid)
        if self.include_outside:
            b2, tid2 = _det_box_at(15.0, 7.0, profile, track_id=2.0)
            boxes.append(b2)
            ids.append(tid2)
        confs = [0.9] * len(boxes)
        clss = [2.0] * len(boxes)
        return [_Result(_Boxes(boxes, confs, clss, ids))]


class FakeLaneRuntime:
    sequence_id = "seq"

    @classmethod
    def from_roles(cls, *a, **k):
        return cls()

    def infer(self, bgr, *, frame_id=None, timestamp_ns=None):
        h, w = bgr.shape[:2]
        profile = _profile()
        return {
            "schema": "lane-frame-v1",
            "frame_id": frame_id,
            "timestamp_ns": int(timestamp_ns),
            "image_wh": [int(w), int(h)],
            "model": {
                "model_id": "clrnet-r18",
                "role": "desktop_accuracy",
                "onnx_sha256": "c" * 64,
                "provider": "CPUExecutionProvider",
                "fallback_reason": None,
            },
            "status": "ok",
            "lanes": [
                {"lane_index": 0, "ego_side": "ego_left", "confidence": 0.9,
                 "points_px": _ground_to_px_polyline(1.75, profile)},
                {"lane_index": 1, "ego_side": "ego_right", "confidence": 0.8,
                 "points_px": _ground_to_px_polyline(-1.75, profile)},
            ],
            "domain_note": "test",
            "timing_ms": {"preprocess": 0.1, "inference": 0.2, "postprocess": 0.3},
        }


class FakeVT:
    track_aware = True

    def __init__(self):
        self.calls: list[list] = []

    def classify_frame(self, img, dets):
        self.calls.append(list(dets))
        return [{"label": "low", "confidence": 0.9, "model_id": "fake-vt"} for _ in dets]


def _patch_seq(monkeypatch, *, include_outside=False, vt=None):
    FakeYOLO.include_outside = include_outside

    def _ft(dst_dir: Path) -> Path:
        dst_dir = Path(dst_dir)
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / "bytetrack.yaml"
        if not dst.exists():
            dst.write_text("tracker: bytetrack\n", encoding="utf-8")
        return dst

    monkeypatch.setattr(PR, "frozen_tracker_yaml", _ft)
    monkeypatch.setattr(T, "frozen_tracker_yaml", _ft)
    import types
    import vehicle_type_infer as vti
    fake_ultra = types.ModuleType("ultralytics")
    fake_ultra.YOLO = FakeYOLO
    monkeypatch.setitem(sys.modules, "ultralytics", fake_ultra)
    monkeypatch.setattr(vti, "resolve_weights", lambda result_json, r: Path(r["best_pt"]["path"]))
    monkeypatch.setattr("lane_runtime.LaneRuntime", FakeLaneRuntime)
    if vt is not None:
        orig = PR._load_det

        def _load(*a, **k):
            model, tracker, model_meta, _vt, det_meta, vt_meta, task = orig(*a, **k)
            return model, tracker, model_meta, vt, det_meta, {"mode": "frame"}, task

        monkeypatch.setattr(PR, "_load_det", _load)

def test_sequential_corridor_ego_bin(tmp_path, monkeypatch):
    _patch_seq(monkeypatch)
    imgs = _synth_images(tmp_path, 3)
    det = _det_result(tmp_path)
    roles = _roles(tmp_path)
    cam = _camera_json(tmp_path)
    out = tmp_path / "out_corr"
    rc = PR._run_cli([
        "--images", str(imgs),
        "--out-dir", str(out),
        "--det-result", str(det),
        "--lane-roles", str(roles),
        "--camera-profile", str(cam),
        "--fps", "10",
        "--two-wheeler", "off",
    ])
    assert rc == 0
    corr_path = out / "corridor_frames.jsonl"
    assert corr_path.is_file()
    errs, stats = CFC.validate_corridor_file(corr_path)
    assert errs == [], errs
    rows = [json.loads(l) for l in corr_path.read_text(encoding="utf-8").splitlines() if l]
    assert len(rows) == 3
    assert stats["frames"] == 3
    for row in rows:
        by = {a["key"]: a for a in row["assignments"]}
        assert "1" in by
        assert by["1"]["bin"] == "ego"
    man = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    assert man["corridor"] == "on"
    assert "corridor_frames.jsonl" in man["outputs"]


def test_corridor_off_byte_identical(tmp_path, monkeypatch):
    _patch_seq(monkeypatch)
    imgs = _synth_images(tmp_path, 2)
    det = _det_result(tmp_path)
    roles = _roles(tmp_path)
    cam = _camera_json(tmp_path)
    out_a = tmp_path / "out_a"
    out_b = tmp_path / "out_b"
    base = [
        "--images", str(imgs),
        "--det-result", str(det),
        "--lane-roles", str(roles),
        "--fps", "10",
        "--two-wheeler", "off",
    ]
    assert PR._run_cli(base + ["--out-dir", str(out_a)]) == 0
    assert PR._run_cli(base + ["--out-dir", str(out_b), "--corridor", "off", "--camera-profile", str(cam)]) == 0
    assert (out_a / "track_frames.jsonl").read_bytes() == (out_b / "track_frames.jsonl").read_bytes()
    assert (out_a / "lane_frames.jsonl").read_bytes() == (out_b / "lane_frames.jsonl").read_bytes()
    assert not (out_b / "corridor_frames.jsonl").exists()
    man_b = json.loads((out_b / "run_manifest.json").read_text(encoding="utf-8"))
    assert man_b["corridor"] == "off"


def test_roi_skip_extras_vs_tag(tmp_path, monkeypatch):
    vt_skip = FakeVT()
    _patch_seq(monkeypatch, include_outside=True, vt=vt_skip)
    imgs = _synth_images(tmp_path, 3)
    det = _det_result(tmp_path)
    roles = _roles(tmp_path)
    cam = _camera_json(tmp_path)
    out_skip = tmp_path / "out_skip"
    rc = PR._run_cli([
        "--images", str(imgs), "--out-dir", str(out_skip),
        "--det-result", str(det), "--lane-roles", str(roles),
        "--camera-profile", str(cam), "--roi-mode", "skip-extras",
        "--vt-mode", "frame", "--fps", "10", "--two-wheeler", "off",
    ])
    assert rc == 0
    assert len(vt_skip.calls) >= 2
    assert len(vt_skip.calls[0]) == 2
    for call in vt_skip.calls[1:]:
        tids = {str(item[2]) for item in call}
        assert "2" not in tids
        assert "1" in tids

    vt_tag = FakeVT()
    _patch_seq(monkeypatch, include_outside=True, vt=vt_tag)
    out_tag = tmp_path / "out_tag"
    rc = PR._run_cli([
        "--images", str(imgs), "--out-dir", str(out_tag),
        "--det-result", str(det), "--lane-roles", str(roles),
        "--camera-profile", str(cam), "--roi-mode", "tag",
        "--vt-mode", "frame", "--fps", "10", "--two-wheeler", "off",
    ])
    assert rc == 0
    assert all(len(c) == 2 for c in vt_tag.calls)

def _lane_ground_valid(fid: str, ts: int) -> dict:
    xs = _xs()
    return {
        "frame_id": fid,
        "timestamp_ns": int(ts),
        "left_boundary_ground_points_m": [[float(x), 1.75] for x in xs],
        "right_boundary_ground_points_m": [[float(x), -1.75] for x in xs],
        "valid": True,
        "reason": None,
    }


def _track_row(frame_id: str, ts: int, index: int) -> dict:
    profile = _profile()
    box, _ = _det_box_at(15.0, 0.0, profile, track_id=1.0)
    cp = [(box[0] + box[2]) / 2, box[3]]
    return {
        "schema": "track-frame-v1",
        "frame_id": frame_id,
        "timestamp_ns": int(ts),
        "image_wh": [W, H],
        "source": {"sequence_id": "seq", "frame_index": index},
        "model": {
            "model_id": "yolov10s", "task": "detect",
            "weights_sha256": "ab" * 32, "tracker": "bytetrack",
            "tracker_config_sha256": "cd" * 32,
        },
        "detections": [{
            "track_id": "1", "class_id": 2, "label": "car", "broad_class": "car",
            "confidence": 0.9, "bbox_xyxy_px": box, "contact_point_px": cp,
            "truncated": False, "mask": None, "mask_source": "none",
        }],
        "timing_ms": {"preprocess": 0.1, "inference": 1.0, "postprocess": 0.1, "tracking": 0.1},
    }


def _lane_row(frame_id: str, ts: int) -> dict:
    profile = _profile()
    return {
        "schema": "lane-frame-v1",
        "frame_id": frame_id,
        "timestamp_ns": int(ts),
        "image_wh": [W, H],
        "model": {
            "model_id": "clrnet-r18", "role": "desktop_accuracy",
            "onnx_sha256": "a" * 64, "provider": "CPUExecutionProvider",
            "fallback_reason": None,
        },
        "status": "ok",
        "lanes": [
            {"lane_index": 0, "ego_side": "ego_left", "confidence": 0.9,
             "points_px": _ground_to_px_polyline(1.75, profile)},
            {"lane_index": 1, "ego_side": "ego_right", "confidence": 0.9,
             "points_px": _ground_to_px_polyline(-1.75, profile)},
        ],
        "domain_note": "test",
        "timing_ms": {"preprocess": 0.1, "inference": 1.0, "postprocess": 0.1},
    }


def test_parallel_corridor_and_hook(tmp_path, monkeypatch):
    from lane_ground import load_camera_profile

    cam = _camera_json(tmp_path)
    seen: list = []

    def fake_build(args, sequence_id, id_map, tracker_tmpdir, corridor_bins_ref=None, vt_stats=None):
        backends = []
        camera_profile, camera_meta = load_camera_profile(cam)

        def obj_infer(fr: PRUN.Frame):
            fid = id_map[fr.frame_id]
            return _track_row(fid, int(fr.timestamp_ns), fr.frame_id)

        b_obj = PRUN.Backend("object", lambda img: None)
        b_obj.info = {"model_id": "yolov10s", "weights_sha256": "ab" * 32, "provider": "fake"}
        b_obj._infer_frame = obj_infer
        backends.append(b_obj)

        def lane_infer(fr: PRUN.Frame):
            fid = id_map[fr.frame_id]
            row = _lane_row(fid, int(fr.timestamp_ns))
            return {"lane_row": row, "lane_ground": _lane_ground_valid(fid, int(fr.timestamp_ns))}

        b_lane = PRUN.Backend("lane", lambda img: None)
        b_lane.info = {
            "model_id": "clrnet-r18", "onnx_sha256": "a" * 64,
            "provider": "CPUExecutionProvider", "fallback_reason": None,
        }
        b_lane._infer_frame = lane_infer
        backends.append(b_lane)
        det_meta = {"model_id": "yolov10s", "weights_sha256": "ab" * 32, "provider": "fake"}
        return backends, None, "detect", det_meta, None, dict(b_lane.info), camera_profile, camera_meta

    def fake_hook(frame, track_row, lane_row, lane_ground, depth, ages_ms):
        seen.append(frame.get("corridor"))
        return []

    monkeypatch.setattr(PP, "_build_backends", fake_build)
    monkeypatch.setattr(PP, "load_fusion_hook", lambda spec: fake_hook)

    imgs = _synth_images(tmp_path, 3)
    det = _det_result(tmp_path)
    roles = _roles(tmp_path)
    out = tmp_path / "out_par"
    rc = PP._run_cli([
        "--images", str(imgs), "--out-dir", str(out),
        "--det-result", str(det), "--lane-roles", str(roles),
        "--camera", str(cam), "--no-depth", "--warmup", "0",
        "--fusion-hook", "dummy:hook", "--two-wheeler", "off",
    ])
    assert rc == 0
    corr = out / "parallel" / "corridor_frames.jsonl"
    assert corr.is_file()
    errs, _ = CFC.validate_corridor_file(corr)
    assert errs == [], errs
    assert any(x is not None and isinstance(x, dict) and x.get("schema") == "corridor_frame_v1" for x in seen)


def test_horizon_off_source_none_and_static_assignments(tmp_path, monkeypatch):
    _patch_seq(monkeypatch)
    imgs = _synth_images(tmp_path, 3)
    det = _det_result(tmp_path)
    roles = _roles(tmp_path)
    cam = _camera_json(tmp_path)
    out = tmp_path / "out_hz_off"
    rc = PR._run_cli([
        "--images", str(imgs), "--out-dir", str(out),
        "--det-result", str(det), "--lane-roles", str(roles),
        "--camera-profile", str(cam), "--horizon", "off",
        "--fps", "10", "--two-wheeler", "off",
    ])
    assert rc == 0
    rows = [json.loads(l) for l in (out / "corridor_frames.jsonl").read_text(encoding="utf-8").splitlines() if l]
    assert rows
    for row in rows:
        hz = row["horizon"]
        assert hz["source"] == "none"
        assert hz["offset_deg"] == 0.0
        assert hz["updated"] is False
        by = {a["key"]: a for a in row["assignments"]}
        assert by["1"]["bin"] == "ego"
    man = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    assert man["horizon"] == "off"


def test_horizon_objects_field_present_validator_passes(tmp_path, monkeypatch):
    _patch_seq(monkeypatch)
    imgs = _synth_images(tmp_path, 3)
    det = _det_result(tmp_path)
    roles = _roles(tmp_path)
    cam = _camera_json(tmp_path)
    out = tmp_path / "out_hz_on"
    rc = PR._run_cli([
        "--images", str(imgs), "--out-dir", str(out),
        "--det-result", str(det), "--lane-roles", str(roles),
        "--camera-profile", str(cam), "--horizon", "objects",
        "--fps", "10", "--two-wheeler", "off",
    ])
    assert rc == 0
    corr = out / "corridor_frames.jsonl"
    errs, _ = CFC.validate_corridor_file(corr)
    assert errs == [], errs
    rows = [json.loads(l) for l in corr.read_text(encoding="utf-8").splitlines() if l]
    for row in rows:
        assert "horizon" in row
        assert set(row["horizon"]) == {"offset_deg", "n_window", "updated", "source"}
    man = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    assert man["horizon"] == "objects"
    assert "horizon_p50" in man["timing_ms"]


def test_horizon_validator_rejects_offset_and_extra_keys(tmp_path):
    profile = _profile()
    corr = EC.EgoCorridor(cold_start_width_m=3.5)
    xs = _xs()
    lg = {
        "frame_id": "f0", "timestamp_ns": 0,
        "left_boundary_ground_points_m": [[float(x), 1.75] for x in xs],
        "right_boundary_ground_points_m": [[float(x), -1.75] for x in xs],
        "valid": True, "reason": None,
    }
    corr.update(lg, None, profile, 0, calibration_valid=True)
    state = corr.state_dict(timestamp_ns=0)
    polys = corr.ground_polygons()
    row = EC.corridor_frame_record(state, [], "f0", 0, "test", polys)

    p = tmp_path / "bad_offset.jsonl"
    row["horizon"] = {"offset_deg": 5.1, "n_window": 1, "updated": True, "source": "objects"}
    p.write_text(json.dumps(row) + chr(10), encoding="utf-8")
    errs, _ = CFC.validate_corridor_file(p)
    assert any("offset_deg" in e for e in errs), errs

    p2 = tmp_path / "bad_extra.jsonl"
    row["horizon"] = {"offset_deg": 0.0, "n_window": 0, "updated": False, "source": "none", "extra": 1}
    p2.write_text(json.dumps(row) + chr(10), encoding="utf-8")
    errs, _ = CFC.validate_corridor_file(p2)
    assert errs, "expected schema error for extra key"
