"""Tests for runtime/perception_runtime.py (fakes only — no real models / datasets)."""
from __future__ import annotations

import gc
import hashlib
import weakref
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
sys.path[:0] = [str(MACHINE), str(RUNTIME), str(GATES)]

import perception_runtime as PR  # noqa: E402
import track_tools as T  # noqa: E402


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_png(path: Path, bgr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", bgr)
    assert ok
    buf.tofile(str(path))


def _det_result(tmp: Path, model_id: str = "yolov10s") -> Path:
    weights = tmp / f"{model_id}_best.pt"
    weights.write_bytes(b"fake-weights")
    digest = _sha256(weights)
    doc = {
        "model": model_id,
        "best_pt": {"path": str(weights), "sha256": digest},
    }
    p = tmp / f"result_{model_id}_seed17.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    return p


def _roles(tmp: Path) -> Path:
    doc = {
        "schema": "quan-lane-roles-for-integration-v1",
        "fallback_policy": {"activate": "test", "fail_closed": "test"},
        "roles": {
            "desktop_accuracy": {
                "model_id": "clrnet-r18",
                "onnx": str(tmp / "missing-clr.onnx"),
                "onnx_sha256": "a" * 64,
            },
            "fallback": {
                "model_id": "ufld-r18",
                "onnx": str(tmp / "missing-ufld.onnx"),
                "onnx_sha256": "b" * 64,
            },
        },
    }
    p = tmp / "lane_roles.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    return p


class _Boxes:
    def __init__(self):
        self.xyxy = np.array([[10.0, 10.0, 40.0, 40.0]], dtype=np.float64)
        self.conf = np.array([0.9], dtype=np.float64)
        self.cls = np.array([2.0], dtype=np.float64)  # car
        self.id = np.array([7.0], dtype=np.float64)

    def __len__(self):
        return 1


class _Result:
    def __init__(self):
        self.boxes = _Boxes()
        self.masks = None
        self.names = {2: "car"}
        self.speed = {"preprocess": 1.0, "inference": 5.0, "postprocess": 1.0}


class FakeYOLO:
    def __init__(self, *a, **k):
        self.predictor = object()

    def track(self, img, **kwargs):
        assert img is not None and img.ndim == 3
        return [_Result()]


class FakeLaneRuntime:
    sequence_id = "seq"

    @classmethod
    def from_roles(cls, *a, **k):
        return cls()

    def infer(self, bgr, *, frame_id=None, timestamp_ns=None):
        h, w = bgr.shape[:2]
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
                {
                    "lane_index": 0,
                    "ego_side": "ego_left",
                    "confidence": 0.9,
                    "points_px": [[w * 0.25, float(h - 1)], [w * 0.25, float(max(1, h // 2))], [w * 0.25, 1.0]],
                },
                {
                    "lane_index": 1,
                    "ego_side": "ego_right",
                    "confidence": 0.8,
                    "points_px": [[w * 0.75, float(h - 1)], [w * 0.75, float(max(1, h // 2))], [w * 0.75, 1.0]],
                },
            ],
            "domain_note": "test",
            "timing_ms": {"preprocess": 0.1, "inference": 0.2, "postprocess": 0.3},
        }


def _patch_stack(monkeypatch, *, with_lane=True, with_det=True):
    if with_det:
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
    if with_lane:
        monkeypatch.setattr("lane_runtime.LaneRuntime", FakeLaneRuntime)


def _synth_images(root: Path, n: int = 3) -> Path:
    img_dir = root / "ảnh_cam"
    img_dir.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        bgr = np.zeros((48, 64, 3), dtype=np.uint8)
        bgr[:] = (i * 40, 64, 200)
        cv2.rectangle(bgr, (5, 5), (30, 30), (0, 255, 0), -1)
        _write_png(img_dir / f"f{i:03d}.png", bgr)
    return img_dir


def test_both_streams_share_frame_ids_and_timestamps(tmp_path, monkeypatch):
    _patch_stack(monkeypatch)
    img_dir = _synth_images(tmp_path, 3)
    det = _det_result(tmp_path)
    roles = _roles(tmp_path)
    out = tmp_path / "run_out"
    rc = PR._run_cli([
        "--images", str(img_dir),
        "--out-dir", str(out),
        "--det-result", str(det),
        "--lane-roles", str(roles),
        "--fps", "10",
    ])
    assert rc == 0
    tracks = [json.loads(l) for l in (out / "track_frames.jsonl").read_text(encoding="utf-8").splitlines() if l]
    lanes = [json.loads(l) for l in (out / "lane_frames.jsonl").read_text(encoding="utf-8").splitlines() if l]
    assert len(tracks) == len(lanes) == 3
    assert [r["frame_id"] for r in tracks] == [r["frame_id"] for r in lanes]
    assert [r["timestamp_ns"] for r in tracks] == [r["timestamp_ns"] for r in lanes]
    assert tracks[0]["frame_id"].startswith("ảnh_cam_")


def test_object_only_and_lane_only(tmp_path, monkeypatch):
    _patch_stack(monkeypatch)
    img_dir = _synth_images(tmp_path, 2)
    det = _det_result(tmp_path)
    roles = _roles(tmp_path)
    out_obj = tmp_path / "obj_only"
    rc = PR._run_cli(["--images", str(img_dir), "--out-dir", str(out_obj), "--det-result", str(det)])
    assert rc == 0
    assert (out_obj / "track_frames.jsonl").is_file()
    assert not (out_obj / "lane_frames.jsonl").exists()
    man = json.loads((out_obj / "run_manifest.json").read_text(encoding="utf-8"))
    assert man["models"]["lane"] is None and man["models"]["det"] is not None

    out_lane = tmp_path / "lane_only"
    rc = PR._run_cli(["--images", str(img_dir), "--out-dir", str(out_lane), "--lane-roles", str(roles)])
    assert rc == 0
    assert (out_lane / "lane_frames.jsonl").is_file()
    assert not (out_lane / "track_frames.jsonl").exists()
    man = json.loads((out_lane / "run_manifest.json").read_text(encoding="utf-8"))
    assert man["models"]["det"] is None and man["models"]["lane"] is not None


def test_refuse_when_out_dir_exists(tmp_path, monkeypatch):
    _patch_stack(monkeypatch, with_det=False)
    img_dir = _synth_images(tmp_path, 1)
    roles = _roles(tmp_path)
    out = tmp_path / "exists"
    out.mkdir()
    rc = PR._run_cli(["--images", str(img_dir), "--out-dir", str(out), "--lane-roles", str(roles)])
    assert rc == 2

def test_manifest_sha256_entries_match_files(tmp_path, monkeypatch):
    _patch_stack(monkeypatch)
    img_dir = _synth_images(tmp_path, 2)
    out = tmp_path / "sha_out"
    rc = PR._run_cli([
        "--images", str(img_dir),
        "--out-dir", str(out),
        "--det-result", str(_det_result(tmp_path)),
        "--lane-roles", str(_roles(tmp_path)),
        "--overlay",
    ])
    assert rc == 0
    man_path = out / "run_manifest.json"
    assert man_path.is_file()
    man = json.loads(man_path.read_text(encoding="utf-8"))
    assert man["schema"] == "perception-run-v1"
    assert "run_manifest.json" not in man["outputs"]
    assert "tracker_config_sha256" in man["models"]["det"]
    assert len(man["models"]["det"]["tracker_config_sha256"]) == 64
    for name, digest in man["outputs"].items():
        target = out / name
        assert target.is_file(), name
        assert _sha256(target) == digest


def test_overlay_mp4_readable_frame_count(tmp_path, monkeypatch):
    _patch_stack(monkeypatch)
    img_dir = _synth_images(tmp_path, 4)
    out = tmp_path / "ov_out"
    rc = PR._run_cli([
        "--images", str(img_dir),
        "--out-dir", str(out),
        "--det-result", str(_det_result(tmp_path)),
        "--lane-roles", str(_roles(tmp_path)),
        "--overlay",
        "--fps", "10",
    ])
    assert rc == 0
    assert (out / "overlay.mp4").is_file()
    cap = cv2.VideoCapture(str(out / "overlay.mp4"))
    assert cap.isOpened()
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
    cap.release()
    assert n == 4


def test_validator_failure_keeps_partial(tmp_path, monkeypatch):
    _patch_stack(monkeypatch)
    img_dir = _synth_images(tmp_path, 2)
    out = tmp_path / "bad_out"
    partial = Path(str(out) + ".partial")

    def boom(path, expect_task=None):
        return ["forced validator failure"], {}

    import checks
    monkeypatch.setattr(checks, "_validate_track_file", boom)
    rc = PR._run_cli([
        "--images", str(img_dir),
        "--out-dir", str(out),
        "--det-result", str(_det_result(tmp_path)),
    ])
    assert rc == 1
    assert not out.exists()
    assert partial.is_dir()
    assert (partial / "track_frames.jsonl").is_file()


def test_video_pos_msec_repeat_timestamps_strictly_increasing(tmp_path, monkeypatch):
    _patch_stack(monkeypatch)
    roles = _roles(tmp_path)
    video_path = tmp_path / "clip.mp4"
    video_path.write_bytes(b"fake")
    out = tmp_path / "vid_out"

    class FakeCap:
        def __init__(self):
            self._i = 0
            self._frames = [np.zeros((16, 20, 3), dtype=np.uint8) for _ in range(3)]
            self._msec = [0.0, 5.0, 5.0]

        def isOpened(self):
            return True

        def get(self, prop):
            if prop == cv2.CAP_PROP_FPS:
                return 0.0
            if prop == cv2.CAP_PROP_POS_MSEC:
                idx = max(0, self._i - 1)
                return self._msec[min(idx, len(self._msec) - 1)]
            return 0.0

        def read(self):
            if self._i >= len(self._frames):
                return False, None
            fr = self._frames[self._i]
            self._i += 1
            return True, fr

        def release(self):
            return None

    monkeypatch.setattr(PR.cv2, "VideoCapture", lambda *_a, **_k: FakeCap())
    rc = PR._run_cli([
        "--video", str(video_path),
        "--out-dir", str(out),
        "--lane-roles", str(roles),
        "--fps", "10",
    ])
    assert rc == 0
    rows = [json.loads(l) for l in (out / "lane_frames.jsonl").read_text(encoding="utf-8").splitlines() if l]
    stamps = [r["timestamp_ns"] for r in rows]
    assert stamps[0] == 0
    assert stamps[1] == int(5.0 * 1e6)
    assert stamps[2] == stamps[1] + 1
    assert stamps[0] < stamps[1] < stamps[2]


def test_export_refactored_rows_match_expected(tmp_path, monkeypatch):
    """export() still emits the same track-frame rows for a fake model."""
    _patch_stack(monkeypatch, with_lane=False)
    img_dir = tmp_path / "seq"
    img_dir.mkdir()
    for i in range(2):
        bgr = np.zeros((32, 48, 3), dtype=np.uint8)
        bgr[:] = (10 * i, 20, 30)
        _write_png(img_dir / f"{i:03d}.png", bgr)
    det = _det_result(tmp_path, "yolov10s")
    out = tmp_path / "tracks" / "track_frames.jsonl"

    r = json.loads(det.read_text(encoding="utf-8"))
    tracker = T.frozen_tracker_yaml(out.parent)
    tracker_sha = T.sha256(tracker)
    period_ns = int(round(1e9 / 10.0))
    expected = []
    for i in range(2):
        raw = np.fromfile(str(img_dir / f"{i:03d}.png"), dtype=np.uint8)
        img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        d = T.detection_record("car", 0.9, [10.0, 10.0, 40.0, 40.0], 7.0, None, w, h)
        expected.append({
            "schema": "track-frame-v1",
            "frame_id": f"seq_{i:06d}",
            "timestamp_ns": i * period_ns,
            "image_wh": [w, h],
            "source": {"sequence_id": "seq", "frame_index": i},
            "model": {
                "model_id": "yolov10s",
                "task": "detect",
                "weights_sha256": r["best_pt"]["sha256"],
                "tracker": "bytetrack",
                "tracker_config_sha256": tracker_sha,
            },
            "detections": [d],
            "timing_ms": {"preprocess": 1.0, "inference": 5.0, "postprocess": 1.0},
        })

    info = T.export(det, img_dir, "seq", 10.0, out, device="0", conf=0.25)
    assert info["frames"] == 2
    got = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l]
    assert len(got) == len(expected) == 2
    for g, e in zip(got, expected):
        for key in ("schema", "frame_id", "timestamp_ns", "image_wh", "source", "detections"):
            assert g[key] == e[key]
        assert g["model"] == e["model"]
        assert g["timing_ms"]["preprocess"] == e["timing_ms"]["preprocess"]
        assert g["timing_ms"]["inference"] == e["timing_ms"]["inference"]
        assert g["timing_ms"]["postprocess"] == e["timing_ms"]["postprocess"]
        assert "tracking" in g["timing_ms"]


def test_empty_image_dir_errors_before_out_dir(tmp_path, monkeypatch):
    _patch_stack(monkeypatch, with_det=False)
    empty = tmp_path / "empty_cam"
    empty.mkdir()
    roles = _roles(tmp_path)
    out = tmp_path / "should_not_exist"
    partial = Path(str(out) + ".partial")
    rc = PR._run_cli([
        "--images", str(empty),
        "--out-dir", str(out),
        "--lane-roles", str(roles),
    ])
    assert rc == 2
    assert not out.exists()
    assert not partial.exists()


def test_video_stream_peak_live_frames_bounded(monkeypatch):
    """Streaming must not retain all decoded frames (peak live <= 2)."""
    video_path = Path("clip_mem.mp4")  # never opened for real I/O; FakeCap only
    n = 500
    created_refs: list[weakref.ref] = []
    live = {"n": 0, "max": 0}

    class FakeCap:
        def __init__(self):
            self._i = 0

        def isOpened(self):
            return True

        def get(self, prop):
            if prop == cv2.CAP_PROP_FPS:
                return 25.0
            if prop == cv2.CAP_PROP_POS_MSEC:
                return 0.0
            return 0.0

        def read(self):
            if self._i >= n:
                return False, None

            class _Tracked:
                __slots__ = ("buf", "__weakref__")

                def __init__(self, buf):
                    self.buf = buf
                    live["n"] += 1
                    live["max"] = max(live["max"], live["n"])

                def __del__(self):
                    live["n"] -= 1

            fr = _Tracked(np.zeros((8, 8, 3), dtype=np.uint8))
            created_refs.append(weakref.ref(fr))
            self._i += 1
            return True, fr

        def release(self):
            return None

    monkeypatch.setattr(PR.cv2, "VideoCapture", lambda *_a, **_k: FakeCap())

    sequence_id, write_fps, stream = PR._frame_stream_video(video_path, fps=10.0, max_frames=None)
    assert sequence_id == "clip_mem"
    assert write_fps == 25.0
    assert not isinstance(stream, (list, tuple))

    held = None
    count = 0
    for bgr, frame_id, ts in stream:
        # Drop the previous frame, then request the next (as the runtime loop does).
        held = bgr
        count += 1
        # live counter: +1 on yield-create, -1 when prior frame is collected after we
        # release our only strong ref by moving to the next iteration's assignment.
        assert live["n"] <= 2, live
        gc.collect()
        alive = sum(1 for r in created_refs if r() is not None)
        assert alive <= 2, alive
    assert count == n
    assert live["max"] <= 2, live
    held = None
    gc.collect()


def test_video_pos_msec_nonpositive_uses_cap_fps(tmp_path, monkeypatch):
    _patch_stack(monkeypatch)
    roles = _roles(tmp_path)
    video_path = tmp_path / "fps_clip.mp4"
    video_path.write_bytes(b"fake")
    out = tmp_path / "fps_out"

    class FakeCap:
        def __init__(self):
            self._i = 0
            self._frames = [np.zeros((16, 20, 3), dtype=np.uint8) for _ in range(3)]

        def isOpened(self):
            return True

        def get(self, prop):
            if prop == cv2.CAP_PROP_FPS:
                return 20.0
            if prop == cv2.CAP_PROP_POS_MSEC:
                return 0.0
            return 0.0

        def read(self):
            if self._i >= len(self._frames):
                return False, None
            fr = self._frames[self._i]
            self._i += 1
            return True, fr

        def release(self):
            return None

    monkeypatch.setattr(PR.cv2, "VideoCapture", lambda *_a, **_k: FakeCap())
    rc = PR._run_cli([
        "--video", str(video_path),
        "--out-dir", str(out),
        "--lane-roles", str(roles),
        "--fps", "10",
    ])
    assert rc == 0
    rows = [json.loads(l) for l in (out / "lane_frames.jsonl").read_text(encoding="utf-8").splitlines() if l]
    stamps = [r["timestamp_ns"] for r in rows]
    period = int(1e9 / 20.0)
    assert stamps == [0, period, 2 * period]
