"""Perception runtime: Object (ByteTrack + optional vehicle_type) + Lane -> Khang streams.

One command turns a dash-cam video or image folder into track_frames.jsonl and/or
lane_frames.jsonl with identical frame_id / timestamp_ns, plus an optional overlay.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np

RUNTIME = Path(__file__).resolve().parent
PKG = RUNTIME.parent
sys.path[:0] = [str(PKG / "machine"), str(RUNTIME), str(PKG / "gates")]

from track_tools import DEFAULT_CONF, DEFAULT_IMGSZ, DEFAULT_TRACKER, assert_tracker_protocol_sha, frozen_tracker_yaml, object_frame_record, sha256  # noqa: E402
from two_wheeler import TwoWheelerGrouper  # noqa: E402


def _git_revision() -> str | None:
    try:
        r = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(PKG),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if r.returncode == 0:
            rev = r.stdout.strip()
            return rev or None
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    xs = sorted(float(v) for v in values)
    if len(xs) == 1:
        return round(xs[0], 3)
    rank = (q / 100.0) * (len(xs) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(xs) - 1)
    frac = rank - lo
    return round(xs[lo] * (1.0 - frac) + xs[hi] * frac, 3)


def _read_image(path: Path) -> np.ndarray:
    raw = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size else None
    if img is None:
        raise SystemExit(f"unreadable frame: {path}")
    return img


def _iter_image_paths(directory: Path) -> list[Path]:
    paths = [
        p
        for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]
    return sorted(paths, key=lambda p: p.name)


def _frame_stream_images(
    images_dir: Path, fps: float, max_frames: int | None
) -> tuple[str, float, Iterator[tuple[np.ndarray, str, int]]]:
    paths = _iter_image_paths(images_dir)
    if not paths:
        raise SystemExit(f"no frames in {images_dir}")
    sequence_id = images_dir.name
    write_fps = float(fps)
    period_ns = int(round(1e9 / write_fps))

    def _gen() -> Iterator[tuple[np.ndarray, str, int]]:
        prev_ts = -1
        for i, p in enumerate(paths):
            if max_frames is not None and i >= max_frames:
                break
            bgr = _read_image(p)
            ts = i * period_ns
            if i > 0 and ts <= prev_ts:
                ts = prev_ts + 1
            prev_ts = ts
            yield bgr, f"{sequence_id}_{i:06d}", ts

    return sequence_id, write_fps, _gen()


def _frame_stream_video(
    video_path: Path, fps: float, max_frames: int | None
) -> tuple[str, float, Iterator[tuple[np.ndarray, str, int]]]:
    probe = cv2.VideoCapture(str(video_path))
    if not probe.isOpened():
        raise SystemExit(f"cannot open video {video_path}")
    sequence_id = video_path.stem
    video_fps = float(probe.get(cv2.CAP_PROP_FPS) or 0.0)
    write_fps = video_fps if video_fps > 0 else float(fps)
    probe.release()

    def _gen() -> Iterator[tuple[np.ndarray, str, int]]:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise SystemExit(f"cannot open video {video_path}")
        index = 0
        prev_ts = -1
        try:
            while True:
                if max_frames is not None and index >= max_frames:
                    break
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                if pos_msec > 0:
                    ts = int(pos_msec * 1e6)
                else:
                    ts = int(index * 1e9 / write_fps)
                if index > 0 and ts <= prev_ts:
                    ts = prev_ts + 1
                prev_ts = ts
                yield bgr, f"{sequence_id}_{index:06d}", ts
                index += 1
        finally:
            cap.release()

    return sequence_id, write_fps, _gen()

def _draw_overlay(
    bgr: np.ndarray,
    track_row: dict | None,
    lane_row: dict | None,
    corridor_row: dict | None = None,
    image_polys: dict[str, list] | None = None,
    bin_by_tid: dict[str, str] | None = None,
) -> np.ndarray:
    canvas = bgr.copy()
    n_dets = 0

    def _blend_poly(pts_px: list, color_bgr: tuple[int, int, int], alpha: float) -> None:
        nonlocal canvas
        if not pts_px or len(pts_px) < 3:
            return
        overlay = canvas.copy()
        pts = np.asarray(pts_px, dtype=np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(overlay, [pts], color_bgr)
        cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0, canvas)

    if image_polys:
        _blend_poly(image_polys.get("ego") or [], (0, 255, 0), 0.25)
        for key in ("adj_left", "adj_right"):
            _blend_poly(image_polys.get(key) or [], (0, 255, 255), 0.25)

    if track_row is not None:
        detections = track_row.get("detections", [])
        n_dets = len(detections)
        for d in detections:
            x1, y1, x2, y2 = (int(round(v)) for v in d["bbox_xyxy_px"])
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 255), 2)
            tid = d.get("track_id")
            label = f"{d['label']}#{tid if tid is not None else '-'}"
            vt = d.get("vehicle_type")
            if isinstance(vt, dict) and vt.get("label"):
                label = f"{label} {vt['label']}"
            cv2.putText(
                canvas,
                label,
                (x1, max(0, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
            if bin_by_tid is not None and tid is not None:
                b = bin_by_tid.get(str(tid))
                initial = {
                    "ego": "E",
                    "adj_left": "L",
                    "adj_right": "R",
                    "watch": "W",
                    "outside": "O",
                    "unknown": "U",
                }.get(b or "", "")
                if initial:
                    cv2.putText(
                        canvas,
                        initial,
                        (x2 + 4, y1 + 14),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 255, 0),
                        1,
                        cv2.LINE_AA,
                    )
    if lane_row is not None:
        colors = {
            "ego_left": (0, 255, 0),
            "ego_right": (0, 128, 255),
            "other": (160, 160, 160),
        }
        thicknesses = {"ego_left": 2, "ego_right": 2, "other": 1}
        for lane in lane_row.get("lanes", []):
            side = lane.get("ego_side")
            if side not in colors:
                continue
            pts = np.asarray(lane["points_px"], dtype=np.int32).reshape(-1, 1, 2)
            if len(pts) >= 2:
                cv2.polylines(
                    canvas, [pts], False, colors[side], thicknesses[side], cv2.LINE_AA
                )
    frame_id = ""
    if track_row is not None and track_row.get("frame_id") is not None:
        frame_id = str(track_row["frame_id"])
    elif lane_row is not None and lane_row.get("frame_id") is not None:
        frame_id = str(lane_row["frame_id"])
    if lane_row is not None:
        model = lane_row.get("model") or {}
        lane_part = (
            f"{lane_row.get('status', '-')}/"
            f"{model.get('model_id', '-')}@"
            f"{model.get('provider', '-')}"
        )
    else:
        lane_part = "-/-@-"
    header = f"{frame_id}  lane={lane_part}  dets={n_dets}"
    cv2.putText(
        canvas,
        header,
        (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    if corridor_row is not None:
        corr = corridor_row.get("corridor") or {}
        src = corr.get("source", "-")
        width = corr.get("width_m", "-")
        cv2.putText(
            canvas,
            f"corridor: {src} w={width}",
            (8, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )
    return canvas


def _load_det(
    result_json: Path, out_dir: Path, device: str, vt_car: Path | None, vt_truck: Path | None,
    tracker: str = DEFAULT_TRACKER, conf: float | None = DEFAULT_CONF, imgsz: int = DEFAULT_IMGSZ,
    half: bool | None = None, vt_mode: str = "track", det_engine: Path | None = None,
):
    from vehicle_type_infer import VehicleTypeClassifier, VehicleTypeTrackVoter, load_yolo_weights
    from track_tools import DEFAULT_HALF, effective_conf, _freeze_tracker

    r = json.loads(result_json.read_text(encoding="utf-8"))
    tracker_yaml = _freeze_tracker(out_dir, tracker)
    assert_tracker_protocol_sha(tracker_yaml, tracker)
    model, model_id, task, engine_meta = load_yolo_weights(
        result_json, r, engine=det_engine, protocol_imgsz=DEFAULT_IMGSZ,
    )
    model_meta = {"model_id": model_id, "task": task, "weights_sha256": r["best_pt"]["sha256"]}
    if engine_meta is not None:
        model_meta["engine_sha256"] = engine_meta["engine_sha256"]
        model_meta["engine_built_on"] = engine_meta["engine_built_on"]
    use_half = DEFAULT_HALF if half is None else bool(half)
    if vt_mode not in ("track", "frame"):
        raise SystemExit(f"--vt-mode must be track|frame, got {vt_mode!r}")
    vt = None
    vt_meta = None
    if vt_car or vt_truck:
        if not (vt_car and vt_truck):
            raise SystemExit("--vt-car-result and --vt-truck-result go together")
        clf = VehicleTypeClassifier(vt_car, vt_truck, device=device, half=use_half)
        if vt_mode == "track":
            vt = VehicleTypeTrackVoter(clf)
            vt_meta_mode = vt.params()
        else:
            vt = clf
            vt_meta_mode = {"mode": "frame", "half": use_half}
        car_r = json.loads(Path(vt_car).read_text(encoding="utf-8"))
        truck_r = json.loads(Path(vt_truck).read_text(encoding="utf-8"))
        vt_meta = {
            "car": {
                "model_id": car_r["model"],
                "weights_sha256": car_r["best_pt"]["sha256"],
            },
            "truck": {
                "model_id": truck_r["model"],
                "weights_sha256": truck_r["best_pt"]["sha256"],
            },
            **vt_meta_mode,
        }
    det_meta = {
        "model_id": model_id,
        "weights_sha256": r["best_pt"]["sha256"],
        "tracker": tracker,
        "tracker_config_sha256": sha256(tracker_yaml),
        "imgsz": int(imgsz),
        "conf": effective_conf(conf),
        "half": use_half,
    }
    if engine_meta is not None:
        det_meta["engine_sha256"] = engine_meta["engine_sha256"]
        det_meta["engine_built_on"] = engine_meta["engine_built_on"]
    return model, tracker_yaml, model_meta, vt, det_meta, vt_meta, task


def _run_cli(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--images", type=Path, help="Directory of *.jpg/*.jpeg/*.png")
    src.add_argument("--video", type=Path, help="Video file (cv2.VideoCapture)")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory (must not exist)")
    ap.add_argument("--det-result", type=Path, default=None, help="result_<model>_seed17.json")
    ap.add_argument("--vt-car-result", type=Path, default=None)
    ap.add_argument("--vt-truck-result", type=Path, default=None)
    ap.add_argument("--mask-result", type=Path, default=None, help="result_yolov8s-seg_seed17.json (protocol v2 mask_attach)")
    ap.add_argument("--det-engine", type=Path, default=None, help="optional TensorRT .engine for detector")
    ap.add_argument("--mask-engine", type=Path, default=None, help="optional TensorRT .engine for mask model")
    ap.add_argument("--lane-roles", type=Path, default=None, help="lane_roles.json")
    ap.add_argument("--onnx-dir", type=Path, default=None)
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--device", default="0")
    ap.add_argument("--conf", type=float, default=DEFAULT_CONF, help="protocol v2 default from tracking_protocol_v2.json")
    ap.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ)
    ap.add_argument("--tracker", choices=("bytetrack", "botsort"), default=DEFAULT_TRACKER)
    ap.add_argument("--two-wheeler", choices=("on", "off"), default="on",
                    help="emit track_frame two_wheelers[] grouping (default on)")
    ap.add_argument("--vt-mode", choices=("track", "frame"), default="track",
                    help="vehicle_type: track-level voting (default) or per-frame")
    ap.add_argument("--camera-profile", type=Path, default=None,
                    help="camera_profile_v1 JSON (required with lane+det for ego corridor)")
    ap.add_argument("--corridor", choices=("on", "off"), default="on",
                    help="ego corridor (active only with --det-result + --lane-roles + --camera-profile)")
    ap.add_argument("--roi-mode", choices=("tag", "skip-extras"), default="tag",
                    help="vehicle_type ROI: tag=all tracks; skip-extras=skip previous-frame outside")
    ap.add_argument("--corridor-cold-width-m", type=float, default=None)
    ap.add_argument("--horizon", choices=("objects", "off"), default="objects",
                    help="per-frame pitch from car boxes (active only with corridor; default objects)")
    ap.add_argument("--curvature-mode", choices=("straight", "hold_shape", "ego_motion"),
                    default="hold_shape")
    ap.add_argument("--overlay", action="store_true")
    args = ap.parse_args(argv)

    if args.det_result is None and args.lane_roles is None:
        print("at least one of --det-result / --lane-roles is required", file=sys.stderr)
        return 2

    out_dir = Path(args.out_dir)
    if out_dir.exists():
        print(f"refusing: --out-dir already exists: {out_dir}", file=sys.stderr)
        return 2
    partial = Path(str(out_dir) + ".partial")
    if partial.exists():
        print(f"refusing: partial dir already exists: {partial}", file=sys.stderr)
        return 2

    # Validate / open stream metadata before creating any output directory.
    try:
        if args.images is not None:
            sequence_id, write_fps, frame_iter = _frame_stream_images(
                Path(args.images), args.fps, args.max_frames
            )
            input_meta: dict[str, Any] = {
                "kind": "images",
                "path": str(Path(args.images).resolve()),
                "frames": 0,
            }
        else:
            sequence_id, write_fps, frame_iter = _frame_stream_video(
                Path(args.video), args.fps, args.max_frames
            )
            input_meta = {
                "kind": "video",
                "path": str(Path(args.video).resolve()),
                "frames": 0,
            }
    except SystemExit as exc:
        print(exc.args[0] if exc.args else str(exc), file=sys.stderr)
        return 2

    partial.mkdir(parents=True, exist_ok=False)

    model = tracker = model_meta = vt = None
    det_meta = vt_meta = None
    expect_task = None
    tracker_tmpdir = None
    mask_prov = None
    mask_meta = None
    tw_grouper = TwoWheelerGrouper() if args.two_wheeler == "on" else None
    if args.det_result is not None:
        try:
            tracker_tmpdir = Path(tempfile.mkdtemp(prefix="perception_tracker_"))
            model, tracker, model_meta, vt, det_meta, vt_meta, expect_task = _load_det(
                Path(args.det_result),
                tracker_tmpdir,
                args.device,
                args.vt_car_result,
                args.vt_truck_result,
                tracker=args.tracker,
                conf=args.conf,
                imgsz=args.imgsz,
                vt_mode=args.vt_mode,
                det_engine=args.det_engine,
            )
            if args.mask_result is not None:
                from mask_attach import MaskProvider, reject_mask_result_for_seg_detector
                reject_mask_result_for_seg_detector(model_meta["model_id"], Path(args.mask_result))
                mask_prov = MaskProvider(Path(args.mask_result), device=args.device, engine=args.mask_engine)
                mask_meta = mask_prov.meta()
        except SystemExit as exc:
            print(exc.args[0] if exc.args else str(exc), file=sys.stderr)
            return 2

    lane_rt = None
    if args.lane_roles is not None:
        from lane_runtime import LaneRuntime

        lane_rt = LaneRuntime.from_roles(args.lane_roles, onnx_dir=args.onnx_dir)
        lane_rt.sequence_id = sequence_id

    camera_profile = None
    camera_meta = None
    corridor_reason = None
    if args.camera_profile is not None:
        from lane_ground import load_camera_profile

        try:
            camera_profile, camera_meta = load_camera_profile(args.camera_profile)
        except Exception as exc:  # noqa: BLE001
            print(f"bad --camera-profile: {exc}", file=sys.stderr)
            return 2

    corridor_wanted = args.corridor == "on"
    corridor_active = (
        corridor_wanted
        and model is not None
        and lane_rt is not None
        and camera_profile is not None
    )
    if not corridor_active:
        if not corridor_wanted:
            corridor_reason = "flag_off"
        elif model is None:
            corridor_reason = "missing_det"
        elif lane_rt is None:
            corridor_reason = "missing_lane"
        elif camera_profile is None:
            corridor_reason = "missing_camera_profile"
        else:
            corridor_reason = "inactive"

    corridor = None
    track_history = None
    horizon_est = None
    if corridor_active:
        from ego_corridor import EgoCorridor, TrackHistory

        corridor = EgoCorridor(
            cold_start_width_m=(
                args.corridor_cold_width_m
                if args.corridor_cold_width_m is not None
                else (camera_meta or {}).get("lane_width_prior_m")
            ),
            curvature_mode=args.curvature_mode,
        )
        track_history = TrackHistory()
        if args.horizon == "objects":
            from horizon import ObjectHorizon

            horizon_est = ObjectHorizon()

    track_path = partial / "track_frames.jsonl" if model is not None else None
    lane_path = partial / "lane_frames.jsonl" if lane_rt is not None else None
    corridor_path = partial / "corridor_frames.jsonl" if corridor_active else None
    overlay_path = partial / "overlay.mp4" if args.overlay else None

    track_fh = track_path.open("w", encoding="utf-8", newline="\n") if track_path else None
    lane_fh = lane_path.open("w", encoding="utf-8", newline="\n") if lane_path else None
    corridor_fh = corridor_path.open("w", encoding="utf-8", newline="\n") if corridor_path else None
    writer = None
    object_ms: list[float] = []
    lane_ms: list[float] = []
    mask_ms: list[float] = []
    corridor_ms: list[float] = []
    horizon_ms: list[float] = []
    vt_calls = 0
    vt_skipped = 0
    prev_bins: dict[str, str] = {}
    lane_model_info: dict[str, Any] | None = None
    n_frames = 0
    t_wall0 = time.perf_counter()
    calib_valid = True if camera_meta is None else bool(camera_meta.get("calibration_valid"))

    try:
        for bgr, frame_id, ts in frame_iter:
            track_row = None
            lane_row = None
            corridor_row = None
            image_polys = None
            bin_by_tid: dict[str, str] = {}

            # Lane first (required for corridor ROI before object / vehicle_type).
            if lane_rt is not None:
                t0 = time.perf_counter()
                lane_row = lane_rt.infer(bgr, frame_id=frame_id, timestamp_ns=ts)
                lane_ms.append((time.perf_counter() - t0) * 1000.0)
                lane_model_info = {
                    "model_id": lane_row["model"]["model_id"],
                    "role": lane_row["model"]["role"],
                    "onnx_sha256": lane_row["model"]["onnx_sha256"],
                    "provider": lane_row["model"]["provider"],
                    "fallback_reason": lane_row["model"]["fallback_reason"],
                }
                assert lane_fh is not None
                lane_fh.write(json.dumps(lane_row, ensure_ascii=False) + "\n")

            lane_ground = None
            if corridor_active:
                from lane_ground import lane_row_to_ground

                assert corridor is not None and track_history is not None and camera_profile is not None
                t_c0 = time.perf_counter()
                if lane_row is not None:
                    lane_ground = lane_row_to_ground(lane_row, camera_profile)
                corridor.update(
                    lane_ground,
                    lane_row,
                    camera_profile,
                    int(ts),
                    calibration_valid=calib_valid,
                )
                corridor_ms_pre = (time.perf_counter() - t_c0) * 1000.0
            else:
                corridor_ms_pre = 0.0

            vt_filter = None
            filter_stats = {"passed": 0, "skipped": 0}
            if model is not None and vt is not None and corridor_active and args.roi_mode == "skip-extras":
                bins_snapshot = dict(prev_bins)

                def vt_filter(det, _bins=bins_snapshot, _stats=filter_stats):
                    tid = det.get("track_id")
                    if tid is None:
                        _stats["passed"] += 1
                        return True
                    if _bins.get(str(tid)) == "outside":
                        _stats["skipped"] += 1
                        return False
                    _stats["passed"] += 1
                    return True

            if model is not None:
                t0 = time.perf_counter()
                track_row = object_frame_record(
                    model, tracker, bgr, frame_id, ts, sequence_id, n_frames,
                    model_meta, vt, args.conf, args.device,
                    imgsz=args.imgsz, tracker=args.tracker,
                    two_wheeler=tw_grouper,
                    vt_filter=vt_filter,
                )
                object_ms.append((time.perf_counter() - t0) * 1000.0)
                if vt is not None:
                    if vt_filter is not None:
                        vt_calls += filter_stats["passed"]
                        vt_skipped += filter_stats["skipped"]
                    else:
                        vt_calls += len(track_row.get("detections") or [])
                if mask_prov is not None:
                    from mask_attach import attach_masks
                    t_m = time.perf_counter()
                    seg = mask_prov.predict(bgr)
                    attach_masks(track_row["detections"], seg)
                    mask_ms.append((time.perf_counter() - t_m) * 1000.0)
                assert track_fh is not None
                track_fh.write(json.dumps(track_row, ensure_ascii=False) + "\n")

            if corridor_active and track_row is not None:
                from ego_corridor import assign_tracks, corridor_frame_record

                assert corridor is not None and track_history is not None and camera_profile is not None
                t_c1 = time.perf_counter()
                if horizon_est is not None:
                    t_h0 = time.perf_counter()
                    horizon_info = horizon_est.update(
                        track_row.get("detections") or [], camera_profile
                    )
                    horizon_ms.append((time.perf_counter() - t_h0) * 1000.0)
                    assign_profile = horizon_est.corrected(camera_profile)
                else:
                    horizon_info = {
                        "offset_deg": 0.0,
                        "n_window": 0,
                        "updated": False,
                        "source": "none",
                    }
                    assign_profile = camera_profile
                assignments = assign_tracks(
                    corridor, track_row, assign_profile, track_history, int(ts)
                )
                state = corridor.state_dict(timestamp_ns=int(ts))
                polys = corridor.ground_polygons()
                corridor_row = corridor_frame_record(
                    state,
                    assignments,
                    frame_id,
                    int(ts),
                    getattr(camera_profile, "camera_id", None),
                    polys,
                )
                corridor_row["horizon"] = horizon_info
                corridor_ms.append(corridor_ms_pre + (time.perf_counter() - t_c1) * 1000.0)
                assert corridor_fh is not None
                corridor_fh.write(json.dumps(corridor_row, ensure_ascii=False) + "\n")
                prev_bins = {
                    str(a["track_id"]): a["bin"]
                    for a in assignments
                    if a.get("track_id") is not None
                }
                bin_by_tid = dict(prev_bins)
                if args.overlay:
                    image_polys = corridor.image_polygons(camera_profile)
            elif corridor_active:
                corridor_ms.append(corridor_ms_pre)

            if overlay_path is not None:
                vis = _draw_overlay(
                    bgr,
                    track_row,
                    lane_row,
                    corridor_row=corridor_row,
                    image_polys=image_polys,
                    bin_by_tid=bin_by_tid or None,
                )
                if writer is None:
                    h, w = vis.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(overlay_path), fourcc, float(write_fps), (w, h))
                    if not writer.isOpened():
                        print(f"cannot open VideoWriter for {overlay_path}", file=sys.stderr)
                        return 1
                writer.write(vis)
            n_frames += 1
            if n_frames % 100 == 0:
                print(
                    f"frames={n_frames} object_ms_p50={_percentile(object_ms, 50)} "
                    f"lane_ms_p50={_percentile(lane_ms, 50)} "
                    f"corridor_ms_p50={_percentile(corridor_ms, 50)}",
                    file=sys.stderr,
                )
    finally:
        if track_fh is not None:
            track_fh.close()
        if lane_fh is not None:
            lane_fh.close()
        if corridor_fh is not None:
            corridor_fh.close()
        if writer is not None:
            writer.release()
        if model is not None:
            model.predictor = None
        if tracker_tmpdir is not None:
            import shutil
            shutil.rmtree(tracker_tmpdir, ignore_errors=True)

    if n_frames == 0:
        print("no frames decoded", file=sys.stderr)
        return 1

    input_meta["frames"] = n_frames
    wall_s = max(time.perf_counter() - t_wall0, 1e-9)

    from checks import _validate_track_file
    from lane_frames_check import validate_lane_file

    if track_path is not None:
        try:
            errs, _ = _validate_track_file(track_path, expect_task, allow_mask_attach=mask_prov is not None)
        except TypeError:
            errs, _ = _validate_track_file(track_path, expect_task)
        if errs:
            print("FAIL track_frames.jsonl", file=sys.stderr)
            for e in errs[:20]:
                print(f"  {e}", file=sys.stderr)
            return 1
    if lane_path is not None:
        errs, _ = validate_lane_file(lane_path)
        if errs:
            print("FAIL lane_frames.jsonl", file=sys.stderr)
            for e in errs[:20]:
                print(f"  {e}", file=sys.stderr)
            return 1
    if corridor_path is not None:
        from corridor_frames_check import validate_corridor_file

        errs, _ = validate_corridor_file(corridor_path)
        if errs:
            print("FAIL corridor_frames.jsonl", file=sys.stderr)
            for e in errs[:20]:
                print(f"  {e}", file=sys.stderr)
            return 1

    created_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    timing_ms = {
        "object_p50": _percentile(object_ms, 50),
        "object_p95": _percentile(object_ms, 95),
        "lane_p50": _percentile(lane_ms, 50),
        "lane_p95": _percentile(lane_ms, 95),
        "mask_p50": _percentile(mask_ms, 50),
        "mask_p95": _percentile(mask_ms, 95),
        "corridor_p50": _percentile(corridor_ms, 50),
        "corridor_p95": _percentile(corridor_ms, 95),
        "horizon_p50": _percentile(horizon_ms, 50),
        "horizon_p95": _percentile(horizon_ms, 95),
        "wall_fps": round(n_frames / wall_s, 3),
    }
    models = {"det": det_meta, "vehicle_type": vt_meta, "lane": lane_model_info, "mask": mask_meta}
    artifact_names = [
        n
        for n, p in (
            ("track_frames.jsonl", track_path),
            ("lane_frames.jsonl", lane_path),
            ("corridor_frames.jsonl", corridor_path),
            ("overlay.mp4", overlay_path),
        )
        if p is not None and p.is_file()
    ]
    outputs = {name: sha256(partial / name) for name in artifact_names}
    man_path = partial / "run_manifest.json"
    doc = {
        "schema": "perception-run-v1",
        "created_utc": created_utc,
        "git_revision": _git_revision(),
        "input": input_meta,
        "models": models,
        "timing_ms": timing_ms,
        "outputs": outputs,
        "imgsz": int(args.imgsz),
        "conf": (None if args.det_result is None else (det_meta or {}).get("conf")),
        "tracker": (None if args.det_result is None else args.tracker),
        "half": (None if args.det_result is None else (det_meta or {}).get("half")),
        "vehicle_type_mode": (None if vt_meta is None else vt_meta.get("mode")),
        "two_wheeler": args.two_wheeler,
        "corridor": "on" if corridor_active else "off",
        "horizon": args.horizon,
        "roi_mode": args.roi_mode,
        "vt_calls": vt_calls,
        "vt_skipped": vt_skipped,
    }
    if not corridor_active:
        doc["corridor_reason"] = corridor_reason
    man_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

    partial.replace(out_dir)
    print(f"wrote {n_frames} frames -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_cli())

