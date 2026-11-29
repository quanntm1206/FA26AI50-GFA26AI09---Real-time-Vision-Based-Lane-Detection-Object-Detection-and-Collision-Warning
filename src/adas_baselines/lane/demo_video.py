"""Bounded, local-only, qualitative lane video processing.

This module deliberately cannot infer ego-footprint intrusion or legal status.
Every frame is independent: an empty model output never reuses an older lane.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import time
from typing import Any

import cv2
import numpy as np

from adas_baselines.contracts import LaneEstimate, LanePoint, LanePolyline
from adas_baselines.contracts_v2 import FrameRecordV2, LaneAlert, LanePositionEstimate


@dataclass(frozen=True)
class VideoLimits:
    max_bytes: int = 512 * 1024 * 1024
    max_duration_s: float = 90.0
    max_frames: int = 450
    target_fps: float = 5.0
    max_pixels: int = 3840 * 2160

    def __post_init__(self) -> None:
        if (self.max_bytes <= 0 or self.max_duration_s <= 0 or self.max_frames <= 0
                or self.target_fps <= 0 or self.max_pixels <= 0):
            raise ValueError("video limits must be positive")


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: float
    frame_count: int
    duration_s: float
    size_bytes: int


def classify_input_domain(width: int, height: int) -> tuple[str, tuple[str, ...]]:
    """Flag geometric shift; this is not an image-domain or accuracy validator."""
    if width <= 0 or height <= 0:
        raise ValueError("invalid source dimensions")
    if height > width:
        return "PORTRAIT_UNSUPPORTED", ("PORTRAIT_VIDEO_NOT_VALIDATED",)
    reference_ratio = 1640.0 / 590.0
    ratio = width / height
    if abs(ratio / reference_ratio - 1.0) <= 0.05:
        return "CULANE_ASPECT_COMPATIBLE", ()
    return "ASPECT_SHIFT_UNVALIDATED", ("ASPECT_RATIO_SHIFT_FROM_CULANE",)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_model_manifest(manifest: Path) -> tuple[Path, str]:
    """Resolve only the bundled UFLD model, rejecting traversal and hash drift."""
    manifest = Path(manifest).resolve(strict=True)
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    if payload.get("protocol_version") != "1.0":
        raise ValueError("unsupported model manifest protocol")
    entry = payload.get("models", {}).get("lane", {})
    if entry.get("model_type") != "ufld-r18" or entry.get("path") != "models/lane_detector.onnx":
        raise ValueError("expected bundled ufld-r18 model path")
    expected = entry.get("sha256")
    if not isinstance(expected, str) or len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise ValueError("invalid model SHA-256")
    asset_root = manifest.parent.parent.resolve()
    model = (asset_root / entry["path"]).resolve(strict=True)
    if not model.is_relative_to(asset_root):
        raise ValueError("model path escapes asset root")
    if _sha256(model) != expected:
        raise ValueError("model SHA-256 mismatch")
    return model, expected


def sample_stride(source_fps: float, target_fps: float) -> int:
    if not math.isfinite(source_fps) or not math.isfinite(target_fps) or source_fps <= 0 or target_fps <= 0:
        raise ValueError("invalid FPS")
    return max(1, math.ceil(source_fps / target_fps))


def probe_video(path: Path, limits: VideoLimits = VideoLimits()) -> VideoInfo:
    path = Path(path)
    if not path.is_file() or path.suffix.lower() not in {".mp4", ".mov", ".avi", ".mkv"}:
        raise ValueError("video missing or unsupported extension")
    size = path.stat().st_size
    if size == 0 or size > limits.max_bytes:
        raise ValueError("video empty or exceeds byte limit")
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("video cannot be decoded")
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        orientation = float(cap.get(cv2.CAP_PROP_ORIENTATION_META))
        if not math.isfinite(orientation) or abs(orientation) > 0.5:
            raise ValueError("video orientation metadata is unsupported; export upright frames first")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if width <= 0 or height <= 0 or width * height > limits.max_pixels:
            raise ValueError("video dimensions invalid or too large")
        domain, _ = classify_input_domain(width, height)
        if domain == "PORTRAIT_UNSUPPORTED":
            raise ValueError("portrait video is not validated for this lane demo")
        if not math.isfinite(fps) or fps <= 0 or fps > 240 or count <= 0:
            raise ValueError("video FPS/frame count invalid")
        duration = count / fps
        if duration > limits.max_duration_s:
            raise ValueError("video duration exceeds limit")
        ok, frame = cap.read()
        if not ok or frame is None or frame.shape[:2] != (height, width):
            raise ValueError("first video frame cannot be decoded")
        return VideoInfo(width, height, fps, count, duration, size)
    finally:
        cap.release()


def decode_ufld_logits(logits: np.ndarray, *, width: int, height: int) -> list[np.ndarray]:
    """Port official UFLD CULane decoder, then map its 1640x590 canvas to source pixels."""
    raw = np.asarray(logits)
    if raw.shape != (1, 201, 18, 4) or not np.isfinite(raw).all():
        raise ValueError("UFLD logits must be finite [1,201,18,4]")
    if width <= 0 or height <= 0:
        raise ValueError("invalid source dimensions")
    raw = raw[0, :, ::-1, :].astype(np.float64)
    scores = raw[:-1] - raw[:-1].max(axis=0, keepdims=True)
    probs = np.exp(scores)
    probs /= probs.sum(axis=0, keepdims=True)
    positions = np.sum(probs * np.arange(1, 201)[:, None, None], axis=0)
    positions[np.argmax(raw, axis=0) == 200] = 0
    col_step = 799.0 / 199.0
    lanes: list[np.ndarray] = []
    for slot in range(4):
        if np.count_nonzero(positions[:, slot]) <= 2:
            continue
        points = []
        for row, location in enumerate(positions[:, slot]):
            if location <= 0:
                continue
            x_ref = location * col_step * 1640.0 / 800.0 - 1.0
            y_ref = float(590 - row * 20 - 1)
            x = np.clip(x_ref / 1640.0 * width, 0, width - 1)
            y = np.clip(y_ref / 590.0 * height, 0, height - 1)
            points.append((x, y))
        lanes.append(np.asarray(points, dtype=np.float64))
    return lanes


def qualitative_record(
    lanes: list[np.ndarray], *, frame_id: str, timestamp_ns: int, width: int, height: int,
) -> FrameRecordV2:
    if width <= 0 or height <= 0:
        raise ValueError("invalid image dimensions")
    polylines = []
    for lane in lanes:
        points = np.asarray(lane)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2 or not np.isfinite(points).all():
            raise ValueError("lane points invalid")
        if np.any(points[:, 0] < 0) or np.any(points[:, 0] >= width) or np.any(points[:, 1] < 0) or np.any(points[:, 1] >= height):
            raise ValueError("lane points outside source image")
        polylines.append(LanePolyline("other", tuple(
            LanePoint(float(x) / width, float(y) / height) for x, y in points
        ), 0.0))
    reasons = ("LOOKAHEAD_ONLY", "FOOTPRINT_UNVERIFIED", "LEGAL_UNVERIFIED")
    if not polylines:
        reasons += ("NO_LANE_OBSERVED",)
    position = LanePositionEstimate(
        lane_width_m=None, center_offset_m=None, left_clearance_m=None,
        right_clearance_m=None, left_intrusion_m=None, right_intrusion_m=None,
        correction_to_center_m=None, heading_error_deg=None, lateral_velocity_mps=None,
        time_to_lane_crossing_s=None, uncertainty_m=None, state="UNKNOWN",
        reason_codes=reasons, timestamp_ns=timestamp_ns,
    )
    alert = LaneAlert(
        side=None, position_severity="none", legal_severity="none", intrusion_cm=None,
        correction_direction=None, correction_cm_rounded=None, audio_allowed=False,
        haptic_allowed=False, reason_codes=reasons,
    )
    return FrameRecordV2(
        frame_id=frame_id, timestamp_ns=timestamp_ns,
        lanes=LaneEstimate(polylines=tuple(polylines)) if polylines else None,
        lane_position=position, lane_alert=alert,
    )


class UfldOnnxPredictor:
    def __init__(self, model_path: Path) -> None:
        import onnxruntime as ort

        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if len(inputs) != 1 or inputs[0].name != "images" or list(inputs[0].shape) != [1, 3, 288, 800]:
            raise ValueError("unexpected UFLD ONNX input contract")
        if len(outputs) != 1 or outputs[0].name != "logits" or list(outputs[0].shape) != [1, 201, 18, 4]:
            raise ValueError("unexpected UFLD ONNX output contract")

    def infer(self, frame: np.ndarray) -> tuple[list[np.ndarray], dict[str, float]]:
        from PIL import Image

        height, width = frame.shape[:2]
        start = time.perf_counter()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resized = Image.fromarray(rgb).resize((800, 288), Image.Resampling.BILINEAR)
        array = np.asarray(resized, dtype=np.float32) / 255.0
        mean = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)
        std = np.asarray((0.229, 0.224, 0.225), dtype=np.float32)
        array = np.ascontiguousarray(((array - mean) / std).transpose(2, 0, 1)[None])
        pre = time.perf_counter()
        logits = self.session.run(["logits"], {"images": array})[0]
        inf = time.perf_counter()
        lanes = decode_ufld_logits(logits, width=width, height=height)
        post = time.perf_counter()
        return lanes, {
            "preprocess_ms": (pre - start) * 1000,
            "inference_ms": (inf - pre) * 1000,
            "postprocess_ms": (post - inf) * 1000,
        }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def process_video(
    video_path: Path, output_dir: Path, *, predictor: Any, model_sha256: str,
    limits: VideoLimits = VideoLimits(),
) -> dict[str, Any]:
    info = probe_video(video_path, limits)
    if not isinstance(model_sha256, str) or len(model_sha256) != 64 or any(c not in "0123456789abcdef" for c in model_sha256):
        raise ValueError("invalid model hash")
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"output run already exists: {output_dir}")
    output_dir.mkdir(parents=True)
    manifest: dict[str, Any] = {
        "schema": "quan-lane-demo-v2", "status": "incomplete",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_sha256": _sha256(Path(video_path)), "model_sha256": model_sha256,
        "processor_sha256": _sha256(Path(__file__)),
        "environment": {"python": sys.version.split()[0], "opencv": cv2.__version__,
                        "numpy": np.__version__, "platform": platform.platform()},
        "source": {"width": info.width, "height": info.height, "fps": info.fps,
                   "frame_count": info.frame_count, "duration_s": info.duration_s},
        "timestamp_policy": "cfr_index_over_fps_verified_against_decoder_pts",
        "input_domain": {"status": classify_input_domain(info.width, info.height)[0],
                         "reason_codes": classify_input_domain(info.width, info.height)[1],
                         "note": "aspect compatibility is not road-domain or accuracy validation"},
        "claim_scope": "qualitative_lookahead_only",
        "warnings_enabled": False,
    }
    _write_json(output_dir / "run_manifest.json", manifest)
    cap = cv2.VideoCapture(str(video_path))
    stride = sample_stride(info.fps, limits.target_fps)
    output_fps = info.fps / stride
    writer = cv2.VideoWriter(str(output_dir / "annotated.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), output_fps,
                             (info.width, info.height))
    preview_writer = cv2.VideoWriter(str(output_dir / "annotated.webm"),
                                     cv2.VideoWriter_fourcc(*"VP80"), output_fps,
                                     (info.width, info.height))
    processed = 0
    frames_with_lane_geometry = 0
    try:
        if not cap.isOpened() or not writer.isOpened() or not preview_writer.isOpened():
            raise RuntimeError("video input/output could not be opened")
        with (output_dir / "frames.jsonl").open("w", encoding="utf-8") as stream:
            for index in range(info.frame_count):
                ok, frame = cap.read()
                if not ok or frame is None:
                    raise RuntimeError(f"video decode failed at frame {index}")
                source_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC))
                expected_ms = index / info.fps * 1000.0
                tolerance_ms = max(2.0, 50.0 / info.fps)
                if (not math.isfinite(source_ms) or source_ms < 0
                        or abs(source_ms - expected_ms) > tolerance_ms):
                    raise ValueError("variable-frame-rate or unavailable source timestamps; "
                                     "export constant-frame-rate upright video first")
                if index % stride:
                    continue
                if processed >= limits.max_frames:
                    raise ValueError("sampled frame count exceeds limit")
                if frame.shape[:2] != (info.height, info.width):
                    raise RuntimeError("video frame dimensions changed")
                lanes, timing = predictor.infer(frame)
                timestamp_ns = round(index / info.fps * 1_000_000_000)
                record = qualitative_record(lanes, frame_id=f"demo-{index}",
                                            timestamp_ns=timestamp_ns,
                                            width=info.width, height=info.height)
                overlay = frame.copy()
                pixel_lanes = []
                for lane in lanes:
                    points = np.asarray(lane, dtype=np.float64)
                    pixel_lanes.append(points.tolist())
                    cv2.polylines(overlay, [np.rint(points).astype(np.int32)], False,
                                  (77, 231, 171), 3, cv2.LINE_AA)
                cv2.rectangle(overlay, (0, 0), (info.width, min(info.height, 38)), (15, 25, 31), -1)
                cv2.putText(overlay, "LANE LOOKAHEAD ONLY - NOT VERIFIED INTRUSION",
                            (8, min(info.height - 8, 25)), cv2.FONT_HERSHEY_SIMPLEX,
                            min(0.52, info.width / 850), (235, 240, 232), 1, cv2.LINE_AA)
                writer.write(overlay)
                preview_writer.write(overlay)
                row = {"source_frame_index": index, "timestamp_ns": timestamp_ns,
                       "pixel_lanes": pixel_lanes, "frame_record": record.to_dict(),
                       "timing_ms": timing}
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                processed += 1
                frames_with_lane_geometry += int(record.lanes is not None)
            extra_ok, _ = cap.read()
            if extra_ok:
                raise RuntimeError("source frame count metadata underreported decoded frames")
        if processed == 0:
            raise ValueError("no frames processed")
    except Exception as exc:
        manifest.update(error_type=type(exc).__name__, error=str(exc), processed_frames=processed)
        _write_json(output_dir / "run_manifest.json", manifest)
        raise
    finally:
        cap.release()
        writer.release()
        preview_writer.release()
    output_valid = True
    for name in ("annotated.mp4", "annotated.webm"):
        rendered = cv2.VideoCapture(str(output_dir / name))
        try:
            rendered_count = int(rendered.get(cv2.CAP_PROP_FRAME_COUNT)) if rendered.isOpened() else 0
            first_ok, _ = rendered.read() if rendered.isOpened() else (False, None)
            output_valid = output_valid and first_ok and rendered_count == processed
        finally:
            rendered.release()
    if not output_valid:
        manifest.update(status="incomplete", error_type="RuntimeError",
                        error="annotated video missing or frame count mismatch",
                        processed_frames=processed)
        _write_json(output_dir / "run_manifest.json", manifest)
        raise RuntimeError("annotated video missing or frame count mismatch")
    manifest.update(status="complete", processed_frames=processed,
                    lane_observation={
                        "frames_with_lane_geometry": frames_with_lane_geometry,
                        "frames_without_lane_geometry": processed - frames_with_lane_geometry,
                        "fraction_with_lane_geometry": frames_with_lane_geometry / processed,
                        "claim_scope": "model_output_presence_not_accuracy",
                    },
                    sampled_fps=output_fps,
                    artifacts={name: _sha256(output_dir / name)
                               for name in ("frames.jsonl", "annotated.mp4", "annotated.webm")})
    _write_json(output_dir / "run_manifest.json", manifest)
    audit = audit_demo_run(output_dir)
    if audit["status"] != "complete":
        manifest.update(status="incomplete", reason_codes=audit["reason_codes"])
        _write_json(output_dir / "run_manifest.json", manifest)
        raise RuntimeError("final demo artifact audit failed: " + ", ".join(audit["reason_codes"]))
    return manifest


def audit_demo_run(run_dir: Path) -> dict[str, Any]:
    """Recheck frozen per-frame contract, media coverage and content hashes."""
    run_dir = Path(run_dir)
    reasons: set[str] = set()
    try:
        manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        schema = manifest.get("schema")
        if schema not in {"quan-lane-demo-v1", "quan-lane-demo-v2"} or manifest.get("status") != "complete":
            reasons.add("MANIFEST_INCOMPLETE")
        if (manifest.get("warnings_enabled") is not False
                or manifest.get("claim_scope") != "qualitative_lookahead_only"):
            reasons.add("UNSAFE_MANIFEST_CLAIM")
        expected = manifest.get("artifacts", {})
        if set(expected) != {"frames.jsonl", "annotated.mp4", "annotated.webm"}:
            reasons.add("ARTIFACT_SET_INVALID")
        for name, digest in expected.items():
            if name not in {"frames.jsonl", "annotated.mp4", "annotated.webm"}:
                continue
            file = run_dir / name
            if not file.is_file() or _sha256(file) != digest:
                reasons.add("HASH_MISMATCH")
        source = manifest["source"]
        width, height = int(source["width"]), int(source["height"])
        fps, source_count = float(source["fps"]), int(source["frame_count"])
        processed = int(manifest["processed_frames"])
        if (width <= 0 or height <= 0 or not math.isfinite(fps) or fps <= 0
                or source_count <= 0 or processed <= 0 or processed > source_count):
            reasons.add("SOURCE_METADATA_INVALID")
            return {"status": "incomplete", "reason_codes": sorted(reasons)}
        domain_status, domain_reasons = classify_input_domain(width, height)
        declared_domain = manifest.get("input_domain", {})
        if (not isinstance(declared_domain, dict)
                or declared_domain.get("status") != domain_status
                or tuple(declared_domain.get("reason_codes", ())) != domain_reasons):
            reasons.add("DOMAIN_METADATA_INVALID")
        rows = [json.loads(line) for line in (run_dir / "frames.jsonl").read_text(encoding="utf-8").splitlines()]
        if len(rows) != processed:
            reasons.add("RECORD_COUNT_MISMATCH")
        previous_index = -1
        previous_time = -1
        observed_frames = 0
        for row in rows:
            index = row["source_frame_index"]
            timestamp = row["timestamp_ns"]
            if (type(index) is not int or index <= previous_index or index >= source_count
                    or type(timestamp) is not int or timestamp <= previous_time
                    or timestamp != round(index / fps * 1_000_000_000)):
                reasons.add("TIMESTAMP_OR_INDEX_INVALID")
            previous_index, previous_time = index, timestamp
            record = FrameRecordV2.from_dict(row["frame_record"])
            position, alert = record.lane_position, record.lane_alert
            if (record.timestamp_ns != timestamp or position is None or alert is None
                    or record.detections or record.depth is not None or record.risk is not None
                    or position.state != "UNKNOWN"
                    or any(getattr(position, item.name) is not None for item in fields(position)
                           if item.name not in {"state", "reason_codes", "timestamp_ns"})
                    or alert.side is not None or alert.position_severity != "none"
                    or alert.legal_severity != "none" or alert.intrusion_cm is not None
                    or alert.correction_direction is not None or alert.correction_cm_rounded is not None
                    or alert.audio_allowed or alert.haptic_allowed
                    or not {"LOOKAHEAD_ONLY", "FOOTPRINT_UNVERIFIED", "LEGAL_UNVERIFIED"}.issubset(position.reason_codes)
                    or not {"LOOKAHEAD_ONLY", "FOOTPRINT_UNVERIFIED", "LEGAL_UNVERIFIED"}.issubset(alert.reason_codes)
                    or (record.lanes is None and "NO_LANE_OBSERVED" not in position.reason_codes)):
                reasons.add("UNSAFE_CONTRACT_CLAIM")
            pixels = row["pixel_lanes"]
            observed_frames += int(bool(pixels))
            polylines = () if record.lanes is None else record.lanes.polylines
            if len(pixels) != len(polylines):
                reasons.add("LANE_COUNT_MISMATCH")
            for lane, polyline in zip(pixels, polylines):
                if polyline.role != "other" or polyline.confidence != 0.0 or len(lane) != len(polyline.points):
                    reasons.add("LANE_ROLE_OR_LENGTH_INVALID")
                    continue
                for pair, point in zip(lane, polyline.points):
                    if (len(pair) != 2 or not all(math.isfinite(float(v)) for v in pair)
                            or not (0 <= pair[0] < width and 0 <= pair[1] < height)
                            or abs(point.x * width - pair[0]) > 1e-5
                            or abs(point.y * height - pair[1]) > 1e-5):
                        reasons.add("COORDINATE_MISMATCH")
        if schema == "quan-lane-demo-v2":
            observation = manifest.get("lane_observation")
            if (not isinstance(observation, dict)
                    or type(observation.get("frames_with_lane_geometry")) is not int
                    or type(observation.get("frames_without_lane_geometry")) is not int
                    or type(observation.get("fraction_with_lane_geometry")) not in {int, float}
                    or not math.isfinite(observation["fraction_with_lane_geometry"])
                    or observation["frames_with_lane_geometry"] != observed_frames
                    or observation["frames_without_lane_geometry"] != processed - observed_frames
                    or abs(observation["fraction_with_lane_geometry"] - observed_frames / processed) > 1e-12
                    or observation.get("claim_scope") != "model_output_presence_not_accuracy"):
                reasons.add("OBSERVATION_COUNT_MISMATCH")
        for name in ("annotated.mp4", "annotated.webm"):
            cap = cv2.VideoCapture(str(run_dir / name))
            try:
                if not cap.isOpened() or int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != processed:
                    reasons.add("VIDEO_COVERAGE_MISMATCH")
            finally:
                cap.release()
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, ZeroDivisionError) as exc:
        reasons.add("AUDIT_ERROR")
        return {"status": "incomplete", "reason_codes": sorted(reasons),
                "error": type(exc).__name__ + ": " + str(exc)}
    return {"status": "complete" if not reasons else "incomplete",
            "reason_codes": sorted(reasons), "processed_frames": processed}
