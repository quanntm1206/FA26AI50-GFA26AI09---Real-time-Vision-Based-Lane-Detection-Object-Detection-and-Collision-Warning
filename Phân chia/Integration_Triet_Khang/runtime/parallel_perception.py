"""Real-time parallel Object + Lane + Depth perception with optional fusion hook.

Uses object_rv2.parallel_pipeline.parallel_runner scheduling (imported, not copied).
Streaming variant of run_parallel lives in this file (see run_parallel_stream).
"""
from __future__ import annotations

import argparse
import importlib
import json
import logging
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

import cv2
import numpy as np

_LOG = logging.getLogger(__name__)

RUNTIME = Path(__file__).resolve().parent
PKG = RUNTIME.parent
REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [
    str(REPO_ROOT),
    str(REPO_ROOT / "src"),
    str(REPO_ROOT / "object_rv2" / "parallel_pipeline"),
    str(PKG / "machine"),
    str(RUNTIME),
    str(PKG / "gates"),
]

import parallel_runner as PR  # noqa: E402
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


def load_fusion_hook(spec: str) -> Callable[..., list[dict[str, Any]]]:
    if ":" not in spec:
        raise SystemExit(f"--fusion-hook must be package.module:function, got {spec!r}")
    mod_name, func_name = spec.rsplit(":", 1)
    mod = importlib.import_module(mod_name)
    fn = getattr(mod, func_name, None)
    if not callable(fn):
        raise SystemExit(f"fusion hook not callable: {spec}")
    return fn


def _resolve_max_inflight(source_fps: float, max_inflight: int | None) -> int:
    if max_inflight is not None:
        return int(max_inflight)
    return 2 if float(source_fps) > 0 else 0


def _gpu_name() -> str | None:
    try:
        import torch

        if torch.cuda.is_available():
            return str(torch.cuda.get_device_name())
    except Exception:  # noqa: BLE001
        return None
    return None


def _gpu_peak_allocated_mb_torch() -> float | None:
    """Peak CUDA allocator use (MB), same definition as parallel_runner.gpu_peak_mb."""
    try:
        import torch

        return round(torch.cuda.max_memory_allocated() / 1e6, 1) if torch.cuda.is_available() else None
    except ImportError:
        return None


def _lane_onnx_providers_active(lane_rt) -> list:
    """Active ONNX Runtime EPs from the lane session, or [] when no session."""
    backend = getattr(lane_rt, "backend", None)
    session = getattr(backend, "session", None) if backend is not None else None
    if session is None:
        return []
    return list(session.get_providers())


def _latency_result(gpu_name: str | None) -> str:
    if gpu_name is not None and "4060" in gpu_name:
        return "FINAL"
    return "PROVISIONAL"


def _chain_frames(first: PR.Frame, rest: Iterator[PR.Frame]) -> Iterator[PR.Frame]:
    yield first
    yield from rest


def _warmup_backends(
    backends: list[PR.Backend],
    first: PR.Frame,
    n: int,
    *,
    model=None,
    conf: float | None = DEFAULT_CONF,
    imgsz: int = DEFAULT_IMGSZ,
    device: str = "0",
) -> None:
    """Run each backend N times on the first frame before timing; discard all outputs.

    The object backend is warmed through its real path (model.track with the run's half/imgsz/tracker,
    vehicle_type, two_wheeler) and its predictor is kept; only tracker/vote state is reset afterwards.
    Warming with model.predict and then dropping the predictor rebuilt it (FP16 + tracker) on the first
    live frame, which stalled ~1-3 s and dropped 13-29 frames at 10 FPS (KITTI 0000, 2026-10-11).
    model/conf/imgsz/device are kept for call compatibility only.
    """
    if n <= 0:
        return
    for b in backends:
        infer_frame = getattr(b, "_infer_frame", None)
        for _ in range(n):
            if infer_frame is not None:
                infer_frame(first)
            else:
                b.infer(first.image)
    for b in backends:
        reset = getattr(b, "_reset_state", None)
        if callable(reset):
            reset()


# Streaming variant of parallel_runner.run_parallel: same admission/fuse algorithm, but
# frames arrive from an iterator (no full-video buffering).
def run_parallel_stream(
    backends: list[PR.Backend],
    frames: Iterator[PR.Frame],
    stale_ms: float = PR.STALE_MS_DEFAULT,
    fps: float = 0.0,
    every: dict[str, int] | None = None,
    max_inflight: int = 0,
    dropped: list[int] | None = None,
    on_fused: Callable[[PR.Frame, dict, list[PR.Output]], None] | None = None,
) -> list[dict]:
    every = every or {}
    inboxes = {b.name: queue.Queue(maxsize=2) for b in backends}
    results: queue.Queue = queue.Queue()

    def worker(b: PR.Backend):
        while True:
            fr = inboxes[b.name].get()
            if fr is None:
                return
            results.put(run_one_frame_aware(b, fr))

    threads = [threading.Thread(target=worker, args=(b,), daemon=True, name=b.name) for b in backends]
    for th in threads:
        th.start()
    fusion = PR.Fusion([b.name for b in backends], stale_ms)
    expected: dict[int, int] = {}
    arrived: dict[int, list[PR.Output]] = {}
    by_id: dict[int, PR.Frame] = {}
    admitted: list[int] = []
    state = {"next": 0}

    def try_fuse():
        while state["next"] < len(admitted):
            fid = admitted[state["next"]]
            if len(arrived.get(fid, [])) < expected[fid]:
                return
            fresh = arrived.pop(fid, [])
            fr = by_id[fid]
            rec = fusion.complete(fr, fresh)
            if on_fused is not None:
                on_fused(fr, rec, fresh)
            by_id.pop(fid, None)
            state["next"] += 1

    def drain(block: bool, timeout: float = 30.0) -> bool:
        try:
            o = results.get(timeout=timeout) if block else results.get_nowait()
        except queue.Empty:
            if block and timeout >= 30.0:
                raise RuntimeError("worker timeout (>30 s without output)")
            return False
        arrived.setdefault(o.frame_id, []).append(o)
        try_fuse()
        return True

    start = time.monotonic_ns()
    prev_ts = -1

    def wait_for_camera(index: int) -> int:
        if fps <= 0:
            ts = time.monotonic_ns()
        else:
            target = start + int(index * 1e9 / fps)
            while (remaining := (target - time.monotonic_ns()) / 1e9) > 0:
                drain(block=True, timeout=min(remaining, 0.005))
            ts = target
        return ts

    for i, fr in enumerate(frames):
        ts = wait_for_camera(i)
        if ts <= prev_ts:
            ts = prev_ts + 1
        prev_ts = ts
        fr.timestamp_ns = ts
        while drain(block=False):
            pass
        if max_inflight > 0 and len(admitted) - state["next"] >= max_inflight:
            if dropped is not None:
                dropped.append(fr.frame_id)
            continue
        by_id[fr.frame_id] = fr
        targets = [b for b in backends if PR.due(b, i, every)]
        expected[fr.frame_id] = len(targets)
        admitted.append(fr.frame_id)
        for b in targets:
            while True:
                try:
                    inboxes[b.name].put(fr, timeout=0.005)
                    break
                except queue.Full:
                    drain(block=False)
        while drain(block=False):
            pass
        try_fuse()
    try_fuse()
    while state["next"] < len(admitted):
        drain(block=True)
    for b in backends:
        inboxes[b.name].put(None)
    for th in threads:
        th.join(timeout=5)
    return fusion.records



_RGB_TO_BGR_LOCK = threading.Lock()
_RGB_TO_BGR_CACHE_SRC: np.ndarray | None = None
_RGB_TO_BGR_CACHE_BGR: np.ndarray | None = None


def _rgb_to_bgr(img: np.ndarray) -> np.ndarray:
    """Convert RGB→BGR once per frame object.

    Callers must not modify the returned array: it may be a shared single-entry
    cache hit across object/mask/lane workers on the same input object.
    """
    global _RGB_TO_BGR_CACHE_SRC, _RGB_TO_BGR_CACHE_BGR
    with _RGB_TO_BGR_LOCK:
        if _RGB_TO_BGR_CACHE_SRC is not None and img is _RGB_TO_BGR_CACHE_SRC:
            return _RGB_TO_BGR_CACHE_BGR  # type: ignore[return-value]
        if img.ndim == 3 and img.shape[-1] == 3 and img.dtype == np.uint8:
            out = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        else:
            out = np.ascontiguousarray(img[..., ::-1])
        _RGB_TO_BGR_CACHE_SRC = img
        _RGB_TO_BGR_CACHE_BGR = out
        return out


def make_object_backend(
    *,
    model,
    tracker: Path,
    model_meta: dict[str, Any],
    vt,
    conf: float | None,
    device: str,
    sequence_id: str,
    id_map: dict[int, str],
    ts_map: dict[int, int],
    imgsz: int = DEFAULT_IMGSZ,
    tracker_name: str = DEFAULT_TRACKER,
    two_wheeler: TwoWheelerGrouper | None = None,
    roi_mode: str = "tag",
    corridor_bins_ref: list | None = None,
    vt_stats: dict | None = None,
    gmc_prefetch: bool = False,
    gpu_preprocess: bool = False,
) -> PR.Backend:
    state = {"index": 0, "gpu_preprocess_installed": False}
    gmc_prefetcher = None
    if gmc_prefetch:
        from speedups import GmcPrefetcher

        gmc_prefetcher = GmcPrefetcher()

    def infer(img):
        if img is None:
            raise ValueError("object backend requires an image")
        bgr = _rgb_to_bgr(img)
        # frame_id may not be on the image; runner passes only image. We read maps filled
        # by the stream wrapper just before dispatch via thread-local / closure index.
        raise RuntimeError("object infer must be wrapped with frame context")

    def _vt_filter(det: dict) -> bool:
        # Previous-frame bins (atomic list slot replacement from on_fused).
        bins = {} if not corridor_bins_ref else (corridor_bins_ref[0] or {})
        tid = det.get("track_id")
        if tid is None:
            keep = True
        else:
            keep = bins.get(str(tid)) != "outside"
        if vt_stats is not None:
            if keep:
                vt_stats["calls"] = int(vt_stats.get("calls", 0)) + 1
            else:
                vt_stats["skipped"] = int(vt_stats.get("skipped", 0)) + 1
        return keep

    def _maybe_install_gpu_preprocess() -> None:
        if not gpu_preprocess or state["gpu_preprocess_installed"]:
            return
        if getattr(model, "predictor", None) is None:
            return
        from speedups import install_gpu_preprocess

        install_gpu_preprocess(model)
        state["gpu_preprocess_installed"] = True

    def infer_with_frame(fr: PR.Frame):
        bgr = _rgb_to_bgr(fr.image)
        fid = id_map[fr.frame_id]
        idx = state["index"]
        state["index"] = idx + 1
        vt_filter = _vt_filter if (roi_mode == "skip-extras" and corridor_bins_ref is not None) else None
        if vt is not None and vt_filter is None and vt_stats is not None:
            # tag mode: count after classify via wrapper below
            pass
        _maybe_install_gpu_preprocess()
        if gmc_prefetcher is not None:
            gmc_prefetcher.try_install(model)
            # Submit GMC for this frame before the detector so sparseOptFlow overlaps inference.
            gmc_prefetcher.submit(bgr)
        row = object_frame_record(
            model, tracker, bgr, fid, int(fr.timestamp_ns), sequence_id, idx, model_meta, vt, conf, device,
            imgsz=imgsz, tracker=tracker_name, two_wheeler=two_wheeler,
            vt_filter=vt_filter,
        )
        if gmc_prefetcher is not None:
            gmc_prefetcher.try_install(model)
        _maybe_install_gpu_preprocess()
        if vt is not None and vt_filter is None and vt_stats is not None:
            vt_stats["calls"] = int(vt_stats.get("calls", 0)) + len(row.get("detections") or [])
        return row

    # Custom Backend that uses Frame-aware infer via run_one monkeypatch pattern:
    # We override by wrapping run_one usage — see FrameAwareBackend below.
    b = PR.Backend("object", lambda img: None)
    b.info = {
        "model_id": model_meta.get("model_id"),
        "weights_sha256": model_meta.get("weights_sha256"),
        "provider": f"ultralytics:{device}",
        "engine_sha256": model_meta.get("engine_sha256"),
        "engine_built_on": model_meta.get("engine_built_on"),
    }
    b._infer_frame = infer_with_frame  # type: ignore[attr-defined]
    b._gmc_prefetcher = gmc_prefetcher  # type: ignore[attr-defined]

    def reset_state():
        # Called after warm-up: keep the built predictor (FP16 weights, CUDA kernels) but forget
        # every track, vote and pairing so frame 0 of the real stream starts clean (track ids from 1).
        state["index"] = 0
        if gmc_prefetcher is not None:
            gmc_prefetcher.drain()
        for trk in getattr(getattr(model, "predictor", None), "trackers", None) or []:
            trk.reset()
        for st in (vt, two_wheeler):
            if callable(getattr(st, "reset", None)):
                st.reset()

    b._reset_state = reset_state  # type: ignore[attr-defined]
    return b


def make_mask_backend(
    mask_prov,
    *,
    id_map: dict[int, str],
) -> PR.Backend:
    """Seg predict worker; payload is list[(label, box_xyxy, polygon_px)]. Never reused across frames."""

    def infer_with_frame(fr: PR.Frame):
        bgr = _rgb_to_bgr(fr.image)
        return mask_prov.predict(bgr)

    b = PR.Backend("mask", lambda img: None)
    b.info = dict(mask_prov.meta())
    b.info["provider"] = f"ultralytics:mask"
    b._infer_frame = infer_with_frame  # type: ignore[attr-defined]
    return b


def make_lane_backend(
    lane_rt,
    *,
    camera_profile,
    id_map: dict[int, str],
    ts_map: dict[int, int],
) -> PR.Backend:
    from lane_ground import lane_row_to_ground

    def infer_with_frame(fr: PR.Frame):
        bgr = _rgb_to_bgr(fr.image)
        fid = id_map[fr.frame_id]
        row = lane_rt.infer(bgr, frame_id=fid, timestamp_ns=int(fr.timestamp_ns))
        ground = None
        if camera_profile is not None:
            ground = lane_row_to_ground(row, camera_profile)
        return {"lane_row": row, "lane_ground": ground}

    b = PR.Backend("lane", lambda img: None)
    provider = None
    if getattr(lane_rt, "backend", None) is not None:
        provider = getattr(lane_rt.backend, "provider", None)
    b.info = {
        "model_id": (lane_rt.backend.model_id if lane_rt.backend else "clrnet-r18"),
        "onnx_sha256": (lane_rt.backend.onnx_sha256 if lane_rt.backend else "0" * 64),
        "provider": provider or "none",
        "fallback_reason": lane_rt.fallback_reason,
        "onnx_providers_active": _lane_onnx_providers_active(lane_rt),
    }
    b._infer_frame = infer_with_frame  # type: ignore[attr-defined]
    return b


def make_depth_backend(
    model_id: str,
    device: str,
    size: tuple[int, int],
    *,
    id_map: dict[int, str],
) -> PR.Backend:
    """Same Depth-Anything-V2 direct path as parallel_runner.depth_backend, but payload is the map."""
    import torch
    from transformers import AutoModelForDepthEstimation

    w, h = size
    if w % 14 or h % 14:
        raise SystemExit(f"--depth-size {w}x{h}: both must be multiples of 14")
    cuda = torch.cuda.is_available() and str(device).isdigit()
    dev = torch.device(f"cuda:{device}" if cuda else "cpu")
    dtype = torch.float16 if cuda else torch.float32
    stream = torch.cuda.Stream(device=dev) if cuda else None
    model = AutoModelForDepthEstimation.from_pretrained(model_id, dtype=dtype).to(dev).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev, dtype=dtype).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev, dtype=dtype).view(1, 3, 1, 1)

    def run(img: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(np.ascontiguousarray(cv2.resize(img, (w, h)))).to(dev, non_blocking=True)
        x = (x.permute(2, 0, 1)[None].to(dtype) / 255.0 - mean) / std
        with torch.inference_mode():
            d = model(pixel_values=x).predicted_depth
        arr = d.detach().float().cpu().numpy()
        if arr.ndim == 3:
            arr = arr[0]
        return np.asarray(arr, dtype=np.float32)

    def infer_with_frame(fr: PR.Frame):
        img = fr.image
        if stream is not None:
            with torch.cuda.stream(stream):
                depth = run(img)
            stream.synchronize()
        else:
            depth = run(img)
        fh, fw = img.shape[:2]
        return {
            "map": depth,
            "input_wh": [int(w), int(h)],
            "frame_wh": [int(fw), int(fh)],
            "frame_id": id_map[fr.frame_id],
        }

    b = PR.Backend("depth", lambda img: None)
    b.info = {
        "model_id": model_id,
        "depth_impl": "direct",
        "depth_input_wh": [int(w), int(h)],
        "dtype": str(dtype),
        "provider": str(dev),
    }
    b._infer_frame = infer_with_frame  # type: ignore[attr-defined]

    def close():
        del model

    b.close = close
    return b


def run_one_frame_aware(backend: PR.Backend, fr: PR.Frame) -> PR.Output:
    t = time.perf_counter()
    try:
        infer_frame = getattr(backend, "_infer_frame", None)
        if infer_frame is not None:
            payload, err = infer_frame(fr), None
        else:
            payload, err = backend.infer(fr.image), None
    except Exception as exc:  # noqa: BLE001 — fail-closed like parallel_runner
        payload, err = None, f"{type(exc).__name__}: {exc}"[:300]
    return PR.Output(
        backend.name, fr.frame_id, (time.perf_counter() - t) * 1000, time.monotonic_ns(), payload, err
    )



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
            "car": {"model_id": car_r["model"], "weights_sha256": car_r["best_pt"]["sha256"]},
            "truck": {"model_id": truck_r["model"], "weights_sha256": truck_r["best_pt"]["sha256"]},
            **vt_meta_mode,
        }
    det_meta = {
        "model_id": model_id,
        "weights_sha256": r["best_pt"]["sha256"],
        "tracker": tracker,
        "tracker_config_sha256": sha256(tracker_yaml),
        "provider": f"ultralytics:{device}",
        "imgsz": int(imgsz),
        "conf": effective_conf(conf),
        "half": use_half,
    }
    if engine_meta is not None:
        det_meta["engine_sha256"] = engine_meta["engine_sha256"]
        det_meta["engine_built_on"] = engine_meta["engine_built_on"]
    return model, tracker_yaml, model_meta, vt, det_meta, vt_meta, task

def _frame_iter_images(
    images_dir: Path, max_frames: int | None, sequence_id: str, id_map: dict[int, str]
) -> Iterator[PR.Frame]:
    paths = _iter_image_paths(images_dir)
    if not paths:
        raise SystemExit(f"no frames in {images_dir}")
    for i, p in enumerate(paths):
        if max_frames is not None and i >= max_frames:
            break
        bgr = _read_image(p)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        id_map[i] = f"{sequence_id}_{i:06d}"
        yield PR.Frame(i, 0, rgb)


def _open_video_capture(video_path: Path, hw_decode: bool = False) -> tuple[cv2.VideoCapture, bool]:
    """Open a video; optional CAP_FFMPEG HW accel with fallback to a normal open."""
    if hw_decode:
        try:
            cap = cv2.VideoCapture(
                str(video_path),
                cv2.CAP_FFMPEG,
                [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_ANY],
            )
            if cap.isOpened():
                return cap, True
            cap.release()
            _LOG.warning("hw-decode: open failed for %s; falling back to software decode", video_path)
        except Exception as exc:  # noqa: BLE001
            _LOG.warning("hw-decode: unsupported/failed (%s); falling back to software decode", exc)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"cannot open video {video_path}")
    return cap, False


def _frame_iter_video(
    video_path: Path,
    max_frames: int | None,
    sequence_id: str,
    id_map: dict[int, str],
    *,
    decode_thread: bool = False,
    hw_decode: bool = False,
    hw_decode_active_out: list | None = None,
) -> Iterator[PR.Frame]:
    cap, hw_active = _open_video_capture(video_path, hw_decode=hw_decode)
    if hw_decode_active_out is not None:
        hw_decode_active_out.clear()
        hw_decode_active_out.append(bool(hw_active))

    if not decode_thread:
        index = 0
        try:
            while True:
                if max_frames is not None and index >= max_frames:
                    break
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                id_map[index] = f"{sequence_id}_{index:06d}"
                yield PR.Frame(index, 0, rgb)
                index += 1
        finally:
            cap.release()
        return

    q: queue.Queue = queue.Queue(maxsize=4)
    stop = threading.Event()

    def _reader() -> None:
        index = 0
        try:
            while not stop.is_set():
                if max_frames is not None and index >= max_frames:
                    break
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                q.put((index, rgb))
                index += 1
        finally:
            try:
                cap.release()
            except Exception:  # noqa: BLE001
                pass
            q.put(None)

    th = threading.Thread(target=_reader, name="decode-thread", daemon=True)
    th.start()
    try:
        while True:
            item = q.get()
            if item is None:
                break
            index, rgb = item
            id_map[index] = f"{sequence_id}_{index:06d}"
            yield PR.Frame(index, 0, rgb)
    finally:
        stop.set()
        while True:
            try:
                q.get_nowait()
            except queue.Empty:
                break
        th.join(timeout=5.0)



def _parse_cli(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--images", type=Path)
    src.add_argument("--video", type=Path)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--det-result", type=Path, default=None)
    ap.add_argument("--vt-car-result", type=Path, default=None)
    ap.add_argument("--vt-truck-result", type=Path, default=None)
    ap.add_argument("--mask-result", type=Path, default=None, help="result_yolov8s-seg_seed17.json (protocol v2 mask_attach worker)")
    ap.add_argument("--det-engine", type=Path, default=None, help="optional TensorRT .engine for detector")
    ap.add_argument("--mask-engine", type=Path, default=None, help="optional TensorRT .engine for mask model")
    ap.add_argument("--lane-roles", type=Path, default=None)
    ap.add_argument("--onnx-dir", type=Path, default=None)
    ap.add_argument("--camera", type=Path, default=None)
    ap.add_argument("--corridor", choices=("on", "off"), default="on",
                    help="ego corridor (active only with det+lane+camera)")
    ap.add_argument("--roi-mode", choices=("tag", "skip-extras"), default="tag")
    ap.add_argument("--corridor-cold-width-m", type=float, default=None)
    ap.add_argument("--horizon", choices=("objects", "off"), default="objects",
                    help="per-frame pitch from car boxes (active only with corridor; default objects)")
    ap.add_argument("--curvature-mode", choices=("straight", "hold_shape", "ego_motion"),
                    default="hold_shape")
    ap.add_argument(
        "--depth",
        default="depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",
    )
    ap.add_argument("--no-depth", action="store_true")
    ap.add_argument("--depth-size", default="644x364")
    ap.add_argument("--every", nargs="*", default=[], metavar="MODEL=N")
    ap.add_argument("--source-fps", type=float, default=0.0)
    ap.add_argument(
        "--max-inflight",
        type=int,
        default=None,
        help="live policy: drop new frames while this many are unfused "
        "(default: 2 if --source-fps > 0, else 0 = queue everything)",
    )
    ap.add_argument(
        "--warmup",
        type=int,
        default=10,
        help="run each backend N times on the first frame before timing (default 10)",
    )
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--device", default="0")
    ap.add_argument("--conf", type=float, default=DEFAULT_CONF, help="protocol v2 default from tracking_protocol_v2.json")
    ap.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ)
    ap.add_argument("--tracker", choices=("bytetrack", "botsort"), default=DEFAULT_TRACKER)
    ap.add_argument("--vt-mode", choices=("track", "frame"), default="track",
                    help="vehicle_type: track-level voting (default) or per-frame")
    ap.add_argument("--two-wheeler", choices=("on", "off"), default="on",
                    help="emit track_frame two_wheelers[] grouping (default on)")
    ap.add_argument("--fusion-hook", default=None)
    ap.add_argument(
        "--fcw-scale",
        action="store_true",
        default=False,
        help="opt-in scale-based FCW (E4 ln(h) Kalman); requires --fusion-hook; writes parallel/fcw_frames.jsonl",
    )
    ap.add_argument(
        "--fcw-lead-source",
        choices=("lane", "lane+corridor", "lane+corridor-strict"),
        default="lane",
        help=(
            "lead selection for --fcw-scale: lane relation/in_ego_path only, "
            "also ego-corridor bins, or strict ego (overlap>=0.5 and |lat|<=1m)"
        ),
    )
    ap.add_argument("--stale-ms", type=float, default=PR.STALE_MS_DEFAULT)
    ap.add_argument(
        "--gmc-prefetch",
        action="store_true",
        default=False,
        help="overlap BoT-SORT sparseOptFlow GMC with the detector (exact warp equivalence)",
    )
    ap.add_argument(
        "--gpu-preprocess",
        action="store_true",
        default=False,
        help="letterbox/BGR->RGB/CHW/half//255 on GPU from one uint8 upload (detector + mask)",
    )
    ap.add_argument(
        "--decode-thread",
        action="store_true",
        default=False,
        help="decode video frames on a background thread (queue size 4)",
    )
    ap.add_argument(
        "--hw-decode",
        action="store_true",
        default=False,
        help="request OpenCV CAP_FFMPEG hardware decode (falls back if unsupported)",
    )
    ap.add_argument(
        "--worker-processes",
        action="store_true",
        default=False,
        help="run selected backends in spawned processes (opt-in GIL bypass; default off)",
    )
    ap.add_argument(
        "--proc-workers",
        default="object,mask,lane",
        help="comma list of backend names to move into processes when --worker-processes "
        "(default object,mask,lane; others e.g. depth stay as threads)",
    )
    return ap.parse_args(argv)


def _cold_width(cli_value: float | None, camera_meta: dict | None) -> float | None:
    """--corridor-cold-width-m wins; else the camera profile's measured lane_width_prior_m; else ego_corridor default."""
    if cli_value is not None:
        return float(cli_value)
    prior = (camera_meta or {}).get("lane_width_prior_m")
    return None if prior is None else float(prior)


def _build_backends(
    args: argparse.Namespace,
    sequence_id: str,
    id_map: dict[int, str],
    tracker_tmpdir: Path,
    corridor_bins_ref=None,
    vt_stats=None,
    only: set[str] | None = None,
):
    """Build perception backends. ``only`` limits which names are constructed (None = all)."""
    backends: list[PR.Backend] = []
    model = None
    expect_task = None
    det_meta = None
    vt_meta = None
    lane_model_info = None
    camera_profile = None
    camera_meta = None

    def want(name: str) -> bool:
        return only is None or name in only

    if args.camera is not None:
        from lane_ground import load_camera_profile

        camera_profile, camera_meta = load_camera_profile(args.camera)

    if args.det_result is not None and want("object"):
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
            det_engine=getattr(args, "det_engine", None),
        )
        backends.append(
            make_object_backend(
                model=model,
                tracker=tracker,
                model_meta=model_meta,
                vt=vt,
                conf=args.conf,
                device=args.device,
                sequence_id=sequence_id,
                id_map=id_map,
                ts_map={},
                imgsz=args.imgsz,
                tracker_name=args.tracker,
                two_wheeler=(TwoWheelerGrouper() if args.two_wheeler == "on" else None),
                roi_mode=getattr(args, "roi_mode", "tag"),
                corridor_bins_ref=corridor_bins_ref,
                vt_stats=vt_stats,
                gmc_prefetch=bool(getattr(args, "gmc_prefetch", False)),
                gpu_preprocess=bool(getattr(args, "gpu_preprocess", False)),
            )
        )

    if args.lane_roles is not None and want("lane"):
        from lane_runtime import LaneRuntime

        lane_rt = LaneRuntime.from_roles(args.lane_roles, onnx_dir=args.onnx_dir)
        lane_rt.sequence_id = sequence_id
        backends.append(
            make_lane_backend(
                lane_rt,
                camera_profile=camera_profile,
                id_map=id_map,
                ts_map={},
            )
        )
        lane_model_info = dict(backends[-1].info)

    if not args.no_depth and want("depth"):
        dw, dh = (int(v) for v in args.depth_size.lower().split("x"))
        backends.append(make_depth_backend(args.depth, args.device, (dw, dh), id_map=id_map))

    mask_meta = None
    if getattr(args, "mask_result", None) is not None and want("mask"):
        if args.det_result is None:
            raise SystemExit("--mask-result requires --det-result")
        from mask_attach import MaskProvider, reject_mask_result_for_seg_detector
        # expect_task / model_id from det already loaded; mask-only child reads result JSON.
        if det_meta is None:
            det_r = json.loads(Path(args.det_result).read_text(encoding="utf-8"))
            det_model_id = str(det_r.get("model") or det_r.get("model_id") or "")
        else:
            det_model_id = (det_meta or {}).get("model_id") or ""
        reject_mask_result_for_seg_detector(det_model_id, Path(args.mask_result))
        mask_prov = MaskProvider(
            Path(args.mask_result),
            device=args.device,
            engine=getattr(args, "mask_engine", None),
            gpu_preprocess=bool(getattr(args, "gpu_preprocess", False)),
        )
        mask_meta = mask_prov.meta()
        backends.append(make_mask_backend(mask_prov, id_map=id_map))

    return backends, model, expect_task, det_meta, vt_meta, lane_model_info, camera_profile, camera_meta


def _open_outputs(
    parallel_dir: Path,
    backends: list[PR.Backend],
    camera_profile,
    fusion_hook,
    corridor_active: bool = False,
    fcw_scale_active: bool = False,
):
    names = {b.name for b in backends}
    track_fh = (parallel_dir / "track_frames.jsonl").open("w", encoding="utf-8", newline="\n") if "object" in names else None
    lane_fh = (parallel_dir / "lane_frames.jsonl").open("w", encoding="utf-8", newline="\n") if "lane" in names else None
    ground_fh = (
        (parallel_dir / "lane_ground.jsonl").open("w", encoding="utf-8", newline="\n")
        if camera_profile is not None and "lane" in names
        else None
    )
    risk_fh = (
        (parallel_dir / "track_range_risk.jsonl").open("w", encoding="utf-8", newline="\n")
        if fusion_hook is not None
        else None
    )
    corridor_fh = (
        (parallel_dir / "corridor_frames.jsonl").open("w", encoding="utf-8", newline="\n")
        if corridor_active
        else None
    )
    fcw_fh = (
        (parallel_dir / "fcw_frames.jsonl").open("w", encoding="utf-8", newline="\n")
        if fcw_scale_active
        else None
    )
    return track_fh, lane_fh, ground_fh, risk_fh, corridor_fh, fcw_fh


def _make_on_fused(
    *,
    id_map: dict[int, str],
    track_fh,
    lane_fh,
    ground_fh,
    risk_fh,
    corridor_fh,
    fusion_hook,
    fcw_fh=None,
    fcw_scale=None,
    latest_payload: dict[str, Any],
    state: dict[str, Any],
    corridor=None,
    track_history=None,
    camera_profile=None,
    camera_meta=None,
    corridor_bins_ref=None,
    horizon_est=None,
):
    calib_valid = True if camera_meta is None else bool(camera_meta.get("calibration_valid"))

    def on_fused(fr: PR.Frame, rec: dict, fresh: list[PR.Output]) -> None:
        fid = id_map[fr.frame_id]
        fresh_ok: dict[str, Any] = {}
        for o in fresh:
            if o.error is not None or o.payload is None:
                continue
            latest_payload[o.model] = o.payload
            fresh_ok[o.model] = o.payload
            if o.model == "lane" and lane_fh is not None:
                lane_row = dict(o.payload["lane_row"])
                lane_row["timestamp_ns"] = int(fr.timestamp_ns)
                lane_row["frame_id"] = fid
                lane_fh.write(json.dumps(lane_row, ensure_ascii=False) + "\n")
                state["lane_model_info"] = {
                    "model_id": lane_row["model"]["model_id"],
                    "role": lane_row["model"]["role"],
                    "onnx_sha256": lane_row["model"]["onnx_sha256"],
                    "provider": lane_row["model"]["provider"],
                    "fallback_reason": lane_row["model"]["fallback_reason"],
                }
                if ground_fh is not None and o.payload.get("lane_ground") is not None:
                    g = dict(o.payload["lane_ground"])
                    g["timestamp_ns"] = int(fr.timestamp_ns)
                    g["frame_id"] = fid
                    ground_fh.write(json.dumps(g, ensure_ascii=False) + "\n")

        # Object row: write after this frame's object (+ mask if that worker ran). Never reuse a stale mask.
        wrote_object = False
        if "object" in fresh_ok:
            from mask_attach import attach_masks
            row = dict(fresh_ok["object"])
            row["timestamp_ns"] = int(fr.timestamp_ns)
            row["frame_id"] = fid
            if "mask" in fresh_ok:
                attach_masks(row["detections"], fresh_ok["mask"])
            latest_payload["object"] = row
            if track_fh is not None:
                track_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            wrote_object = True

        corridor_frame = None
        bins = None
        assignments = None
        if (
            corridor is not None
            and track_history is not None
            and camera_profile is not None
            and corridor_fh is not None
            and wrote_object
            and latest_payload.get("lane") is not None
        ):
            from ego_corridor import assign_tracks, corridor_frame_record
            import time as _time

            t0 = _time.perf_counter()
            lane_pack = latest_payload.get("lane") or {}
            fresh_lane = "lane" in fresh_ok
            if fresh_lane:
                lg = lane_pack.get("lane_ground")
                lr = lane_pack.get("lane_row")
            else:
                lg = None
                lr = None
            corridor.update(
                lg,
                lr,
                camera_profile,
                int(fr.timestamp_ns),
                calibration_valid=calib_valid,
            )
            track_row = latest_payload["object"]
            if horizon_est is not None:
                t_h0 = _time.perf_counter()
                horizon_info = horizon_est.update(
                    track_row.get("detections") or [], camera_profile
                )
                state.setdefault("horizon_ms", []).append((_time.perf_counter() - t_h0) * 1000.0)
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
                corridor, track_row, assign_profile, track_history, int(fr.timestamp_ns)
            )
            state_c = corridor.state_dict(timestamp_ns=int(fr.timestamp_ns))
            polys = corridor.ground_polygons()
            corridor_frame = corridor_frame_record(
                state_c,
                assignments,
                fid,
                int(fr.timestamp_ns),
                getattr(camera_profile, "camera_id", None),
                polys,
            )
            corridor_frame["horizon"] = horizon_info
            corridor_fh.write(json.dumps(corridor_frame, ensure_ascii=False) + "\n")
            bins = {
                str(a["track_id"]): a["bin"]
                for a in assignments
                if a.get("track_id") is not None
            }
            # Atomic dict replacement for the object worker's vt_filter.
            latest_payload["corridor"] = bins
            if corridor_bins_ref is not None:
                corridor_bins_ref[0] = bins
            latest_payload["corridor_frame"] = corridor_frame
            state.setdefault("corridor_ms", []).append((_time.perf_counter() - t0) * 1000.0)

        if fusion_hook is None or risk_fh is None:
            return
        track_row = latest_payload.get("object")
        if track_row is None:
            return
        track_row = dict(track_row)
        track_row["frame_id"] = fid
        track_row["timestamp_ns"] = int(fr.timestamp_ns)
        lane_pack = latest_payload.get("lane")
        lane_row = None if lane_pack is None else lane_pack.get("lane_row")
        lane_ground = None if lane_pack is None else lane_pack.get("lane_ground")
        depth_pack = latest_payload.get("depth")
        depth_arg = None
        if depth_pack is not None:
            depth_arg = {
                "map": depth_pack["map"],
                "input_wh": depth_pack["input_wh"],
                "frame_wh": depth_pack["frame_wh"],
                "frame_id": depth_pack.get("frame_id"),
            }
        ages_ms = {name: (rec["models"].get(name) or {}).get("age_ms") for name in rec["models"]}
        frame_info = {
            "frame_id": fid,
            "timestamp_ns": int(fr.timestamp_ns),
            "image_wh": (
                [int(fr.image.shape[1]), int(fr.image.shape[0])] if fr.image is not None else None
            ),
            "corridor": corridor_frame if corridor_frame is not None else latest_payload.get("corridor_frame"),
        }
        try:
            rows = fusion_hook(frame_info, track_row, lane_row, lane_ground, depth_arg, ages_ms)
            for row in rows or []:
                risk_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            if fcw_scale is not None and fcw_fh is not None:
                corridor_for_fcw = bins if bins is not None else latest_payload.get("corridor")
                if assignments is not None:
                    corridor_assignments = {
                        str(a["track_id"]): a
                        for a in assignments
                        if a.get("track_id") is not None
                    }
                else:
                    cf = latest_payload.get("corridor_frame") or {}
                    alist = cf.get("assignments") or []
                    corridor_assignments = (
                        {
                            str(a["track_id"]): a
                            for a in alist
                            if isinstance(a, dict) and a.get("track_id") is not None
                        }
                        if alist
                        else None
                    )
                fcw_row = fcw_scale.update(
                    fid,
                    int(fr.timestamp_ns),
                    track_row,
                    rows or [],
                    corridor_bins=corridor_for_fcw,
                    corridor_assignments=corridor_assignments,
                )
                fcw_fh.write(json.dumps(fcw_row, ensure_ascii=False) + "\n")
        except Exception as exc:  # noqa: BLE001
            state["fusion_errors"] = int(state.get("fusion_errors", 0)) + 1
            n_err = int(state["fusion_errors"])
            if n_err == 1:
                traceback.print_exc(file=sys.stderr)
            elif n_err <= 21:
                # first = full traceback; later ones: one line each, max 20 lines
                print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
            codes = list(rec.get("reason_codes") or [])
            if "FUSION_HOOK_ERROR" not in codes:
                codes.append("FUSION_HOOK_ERROR")
            rec["reason_codes"] = sorted(set(codes))
            rec["status"] = "degraded"

    return on_fused


def _run_cli(argv: list[str] | None = None) -> int:
    args = _parse_cli(argv)
    if args.det_result is None and args.lane_roles is None:
        print("at least one of --det-result / --lane-roles is required", file=sys.stderr)
        return 2
    if getattr(args, "fcw_scale", False) and not args.fusion_hook:
        print("--fcw-scale requires --fusion-hook", file=sys.stderr)
        return 2
    _fcw_ls = getattr(args, "fcw_lead_source", "lane")
    if (
        getattr(args, "fcw_scale", False)
        and _fcw_ls in ("lane+corridor", "lane+corridor-strict")
        and getattr(args, "corridor", "on") == "off"
    ):
        print(
            f"--fcw-lead-source {_fcw_ls} requires an active ego corridor "
            "(refusing --corridor off)",
            file=sys.stderr,
        )
        return 2
    every = PR.parse_every(args.every)
    if every.get("object", 1) > 1:
        print("refusing --every object=N with N>1 (ByteTrack is stateful)", file=sys.stderr)
        return 2

    out_dir = Path(args.out_dir)
    if out_dir.exists():
        print(f"refusing: --out-dir already exists: {out_dir}", file=sys.stderr)
        return 2
    partial = Path(str(out_dir) + ".partial")
    if partial.exists():
        print(f"refusing: partial dir already exists: {partial}", file=sys.stderr)
        return 2

    fusion_hook = load_fusion_hook(args.fusion_hook) if args.fusion_hook else None
    id_map: dict[int, str] = {}

    args.hw_decode_active = False
    hw_decode_active_out: list = []
    if args.images is not None:
        images_dir = Path(args.images)
        sequence_id = images_dir.name
        if not _iter_image_paths(images_dir):
            print(f"no frames in {images_dir}", file=sys.stderr)
            return 2
        frame_iter = _frame_iter_images(images_dir, args.max_frames, sequence_id, id_map)
        input_meta: dict[str, Any] = {
            "kind": "images",
            "path": str(images_dir.resolve()),
            "frames": 0,
        }
    else:
        video_path = Path(args.video)
        sequence_id = video_path.stem
        frame_iter = _frame_iter_video(
            video_path,
            args.max_frames,
            sequence_id,
            id_map,
            decode_thread=bool(getattr(args, "decode_thread", False)),
            hw_decode=bool(getattr(args, "hw_decode", False)),
            hw_decode_active_out=hw_decode_active_out,
        )
        input_meta = {"kind": "video", "path": str(video_path.resolve()), "frames": 0}

    partial.mkdir(parents=True, exist_ok=False)
    parallel_dir = partial / "parallel"
    parallel_dir.mkdir(parents=True, exist_ok=True)

    tracker_tmpdir = Path(tempfile.mkdtemp(prefix="parallel_perception_tracker_"))
    backends: list[PR.Backend] = []
    model = None
    track_fh = lane_fh = ground_fh = risk_fh = corridor_fh = fcw_fh = None
    n_frames = 0
    fused: list[dict] = []
    wall_s = 0.0
    expect_task = None
    det_meta = vt_meta = lane_model_info = camera_meta = None
    mask_meta = None
    camera_profile = None
    state: dict[str, Any] = {"fusion_errors": 0, "lane_model_info": None, "corridor_ms": [], "horizon_ms": []}
    corridor_bins_ref: list = [{}]
    vt_stats: dict[str, int] = {"calls": 0, "skipped": 0}
    corridor = None
    track_history = None
    corridor_active = False
    corridor_reason = None
    corridor_fh = None
    fcw_scale = None
    fcw_fh = None

    try:
        try:
            (
                backends,
                model,
                expect_task,
                det_meta,
                vt_meta,
                lane_model_info,
                camera_profile,
                camera_meta,
            ) = _build_backends(
                args,
                sequence_id,
                id_map,
                tracker_tmpdir,
                corridor_bins_ref=corridor_bins_ref,
                vt_stats=vt_stats,
            )
        except TypeError as exc:
            # Test doubles may still use the pre-corridor signature; any other TypeError is a real bug.
            if "corridor_bins_ref" not in str(exc) and "vt_stats" not in str(exc):
                raise
            (
                backends,
                model,
                expect_task,
                det_meta,
                vt_meta,
                lane_model_info,
                camera_profile,
                camera_meta,
            ) = _build_backends(args, sequence_id, id_map, tracker_tmpdir)
        mask_b = next((b for b in backends if b.name == "mask"), None)
        mask_meta = None if mask_b is None else {
            k: mask_b.info.get(k)
            for k in ("model_id", "weights_sha256", "imgsz", "conf", "engine_sha256", "engine_built_on")
            if mask_b.info.get(k) is not None or k in ("model_id", "weights_sha256", "imgsz", "conf")
        }
        state["lane_model_info"] = lane_model_info
        unknown = set(every) - {b.name for b in backends}
        if unknown:
            print(
                f"--every names unknown models: {sorted(unknown)}; known: {[b.name for b in backends]}",
                file=sys.stderr,
            )
            return 2

        proc_worker_names: list[str] = []
        proc_ring = None
        if bool(getattr(args, "worker_processes", False)):
            from proc_workers import wrap_backends

            raw = str(getattr(args, "proc_workers", "object,mask,lane") or "")
            wanted = {p.strip() for p in raw.split(",") if p.strip()}
            args_dict = dict(vars(args))
            args_dict["_sequence_id"] = sequence_id
            backends, proc_ring, proc_worker_names = wrap_backends(
                backends,
                enabled=True,
                worker_names=wanted,
                args_dict=args_dict,
                id_map=id_map,
                warmup_n=int(args.warmup),
            )
            if "object" in proc_worker_names:
                model = None
        args.proc_worker_names = list(proc_worker_names)
        state["proc_ring"] = proc_ring

        names = {b.name for b in backends}
        corridor_wanted = getattr(args, "corridor", "on") == "on"
        corridor_active = (
            corridor_wanted
            and "object" in names
            and "lane" in names
            and camera_profile is not None
        )
        if not corridor_active:
            if not corridor_wanted:
                corridor_reason = "flag_off"
            elif "object" not in names:
                corridor_reason = "missing_det"
            elif "lane" not in names:
                corridor_reason = "missing_lane"
            elif camera_profile is None:
                corridor_reason = "missing_camera"
            else:
                corridor_reason = "inactive"
        else:
            from ego_corridor import EgoCorridor, TrackHistory

            corridor = EgoCorridor(
                cold_start_width_m=_cold_width(getattr(args, "corridor_cold_width_m", None), camera_meta),
                curvature_mode=getattr(args, "curvature_mode", "hold_shape"),
            )
            track_history = TrackHistory()
        horizon_est = None
        if corridor_active and getattr(args, "horizon", "objects") == "objects":
            from horizon import ObjectHorizon

            horizon_est = ObjectHorizon()

        fcw_scale_active = bool(getattr(args, "fcw_scale", False))
        fcw_lead_source = getattr(args, "fcw_lead_source", "lane")
        if (
            fcw_scale_active
            and fcw_lead_source in ("lane+corridor", "lane+corridor-strict")
            and not corridor_active
        ):
            print(
                f"--fcw-lead-source {fcw_lead_source} requires an active ego corridor "
                f"(inactive: {corridor_reason or 'unknown'}; need --corridor on with det+lane+camera)",
                file=sys.stderr,
            )
            return 2
        if fcw_scale_active:
            from fcw_scale import FcwScale

            fcw_scale = FcwScale(lead_source=fcw_lead_source)
        track_fh, lane_fh, ground_fh, risk_fh, corridor_fh, fcw_fh = _open_outputs(
            parallel_dir,
            backends,
            camera_profile,
            fusion_hook,
            corridor_active=corridor_active,
            fcw_scale_active=fcw_scale_active,
        )
        latest_payload: dict[str, Any] = {}
        on_fused = _make_on_fused(
            id_map=id_map,
            track_fh=track_fh,
            lane_fh=lane_fh,
            ground_fh=ground_fh,
            risk_fh=risk_fh,
            corridor_fh=corridor_fh,
            fcw_fh=fcw_fh,
            fusion_hook=fusion_hook,
            fcw_scale=fcw_scale,
            latest_payload=latest_payload,
            state=state,
            corridor=corridor,
            track_history=track_history,
            camera_profile=camera_profile,
            camera_meta=camera_meta,
            corridor_bins_ref=corridor_bins_ref,
            horizon_est=horizon_est,
        )
        max_inflight = _resolve_max_inflight(float(args.source_fps), args.max_inflight)
        args.max_inflight = max_inflight
        try:
            first_frame = next(frame_iter)
        except StopIteration:
            print("no frames decoded", file=sys.stderr)
            return 1
        # Set after the video generator opens the capture (images leave it False).
        if hw_decode_active_out:
            args.hw_decode_active = bool(hw_decode_active_out[0])
        from proc_workers import ProcessBackend

        for b in backends:
            if isinstance(b, ProcessBackend):
                b.ensure_ready(first_frame)
        # Process backends warm up inside the child before READY; only thread backends warm here.
        thread_backends = [b for b in backends if not isinstance(b, ProcessBackend)]
        _warmup_backends(
            thread_backends,
            first_frame,
            int(args.warmup),
            model=model,
            conf=args.conf,
            imgsz=int(args.imgsz),
            device=str(args.device),
        )
        dropped: list[int] = []
        t_wall0 = time.perf_counter()
        fused = run_parallel_stream(
            backends,
            _chain_frames(first_frame, frame_iter),
            stale_ms=float(args.stale_ms),
            fps=float(args.source_fps),
            every=every,
            max_inflight=max_inflight,
            dropped=dropped,
            on_fused=on_fused,
        )
        wall_s = max(time.perf_counter() - t_wall0, 1e-9)
        n_frames = len(fused)
        input_meta["frames"] = n_frames
        state["dropped_frames"] = len(dropped)
        state["offered_frames"] = n_frames + len(dropped)
    finally:
        for fh in (track_fh, lane_fh, ground_fh, risk_fh, corridor_fh, fcw_fh):
            if fh is not None:
                fh.close()
        for b in backends:
            try:
                b.close()
            except Exception:  # noqa: BLE001
                pass
        proc_ring = state.get("proc_ring")
        if proc_ring is not None:
            try:
                proc_ring.close()
            except Exception:  # noqa: BLE001
                pass
        if model is not None:
            model.predictor = None
        shutil.rmtree(tracker_tmpdir, ignore_errors=True)

    if n_frames == 0:
        print("no frames decoded", file=sys.stderr)
        return 1

    return _finalize_outputs(
        args=args,
        partial=partial,
        out_dir=out_dir,
        parallel_dir=parallel_dir,
        fused=fused,
        id_map=id_map,
        wall_s=wall_s,
        n_frames=n_frames,
        input_meta=input_meta,
        every=every,
        backends=backends,
        expect_task=expect_task,
        det_meta=det_meta,
        vt_meta=vt_meta,
        lane_model_info=state.get("lane_model_info") or lane_model_info,
        camera_meta=camera_meta,
        mask_meta=mask_meta,
        fusion_errors=int(state.get("fusion_errors", 0)),
        dropped_frames=int(state.get("dropped_frames", 0)),
        offered_frames=int(state.get("offered_frames", n_frames)),
        corridor_active=corridor_active,
        corridor_reason=corridor_reason,
        corridor_ms=list(state.get("corridor_ms") or []),
        horizon_ms=list(state.get("horizon_ms") or []),
        horizon_flag=getattr(args, "horizon", "objects"),
        vt_calls=int(vt_stats.get("calls", 0)),
        vt_skipped=int(vt_stats.get("skipped", 0)),
    )


def _finalize_outputs(
    *,
    args: argparse.Namespace,
    partial: Path,
    out_dir: Path,
    parallel_dir: Path,
    fused: list[dict],
    id_map: dict[int, str],
    wall_s: float,
    n_frames: int,
    input_meta: dict[str, Any],
    every: dict[str, int],
    backends: list[PR.Backend],
    expect_task,
    det_meta,
    vt_meta,
    lane_model_info,
    camera_meta,
    mask_meta=None,
    fusion_errors: int,
    dropped_frames: int = 0,
    offered_frames: int | None = None,
    corridor_active: bool = False,
    corridor_reason: str | None = None,
    corridor_ms: list | None = None,
    horizon_ms: list | None = None,
    horizon_flag: str = "objects",
    vt_calls: int = 0,
    vt_skipped: int = 0,
) -> int:
    fused_report = []
    for rec in fused:
        r = dict(rec)
        r["frame_id"] = id_map.get(rec["frame_id"], rec["frame_id"])
        fused_report.append(r)

    from checks import _validate_track_file
    from lane_frames_check import validate_lane_file

    track_path = parallel_dir / "track_frames.jsonl"
    lane_path = parallel_dir / "lane_frames.jsonl"
    if track_path.is_file():
        try:
            errs, _ = _validate_track_file(track_path, expect_task, allow_mask_attach=mask_meta is not None)
        except TypeError:
            errs, _ = _validate_track_file(track_path, expect_task)
        if errs:
            print("FAIL track_frames.jsonl", file=sys.stderr)
            for e in errs[:20]:
                print(f"  {e}", file=sys.stderr)
            return 1
    if lane_path.is_file():
        errs, _ = validate_lane_file(lane_path)
        if errs:
            print("FAIL lane_frames.jsonl", file=sys.stderr)
            for e in errs[:20]:
                print(f"  {e}", file=sys.stderr)
            return 1
    corridor_path = parallel_dir / "corridor_frames.jsonl"
    if corridor_path.is_file():
        from corridor_frames_check import validate_corridor_file

        errs, _ = validate_corridor_file(corridor_path)
        if errs:
            print("FAIL corridor_frames.jsonl", file=sys.stderr)
            for e in errs[:20]:
                print(f"  {e}", file=sys.stderr)
            return 1

    summary = PR.summarize(fused_report, wall_s)
    summary["dropped_frames"] = int(dropped_frames)
    summary["offered_frames"] = int(n_frames if offered_frames is None else offered_frames)
    if fusion_errors:
        summary.setdefault("reason_counts", {})
        summary["reason_counts"]["FUSION_HOOK_ERROR"] = int(
            summary["reason_counts"].get("FUSION_HOOK_ERROR", 0)
        ) + fusion_errors

    models_doc = {
        "det": det_meta,
        "vehicle_type": vt_meta,
        "lane": lane_model_info,
        "depth": next((b.info for b in backends if b.name == "depth"), None),
        "mask": mask_meta,
        "camera": {
            "path": str(Path(args.camera).resolve()) if args.camera else None,
            "calibration_valid": None if camera_meta is None else camera_meta.get("calibration_valid"),
            "source": None if camera_meta is None else camera_meta.get("source"),
        },
    }
    speedups = {
        "gmc_prefetch": bool(getattr(args, "gmc_prefetch", False)),
        "gpu_preprocess": bool(getattr(args, "gpu_preprocess", False)),
        "decode_thread": bool(getattr(args, "decode_thread", False)),
        "hw_decode_active": bool(getattr(args, "hw_decode_active", False)),
        "worker_processes": {
            "enabled": bool(getattr(args, "worker_processes", False)),
            "workers": list(getattr(args, "proc_worker_names", []) or []),
        },
    }
    for b in backends:
        pref = getattr(b, "_gmc_prefetcher", None)
        if pref is not None and hasattr(pref, "stats"):
            speedups["gmc_prefetch_stats"] = pref.stats()
            break
    report = {
        "schema": "object-rv2-parallel-v3",
        "dummy": False,
        "models": [b.name for b in backends],
        "backend_info": {b.name: b.info for b in backends},
        "stale_ms": float(args.stale_ms),
        "source_fps": float(args.source_fps),
        "every": every,
        "max_inflight": int(getattr(args, "max_inflight", 0) or 0),
        "gpu_name": (gpu := _gpu_name()),
        "latency_result": _latency_result(gpu),
        "gpu_peak_allocated_mb_torch": _gpu_peak_allocated_mb_torch(),
        "runs": {"parallel": summary},
        "models_meta": models_doc,
        "fusion_hook": args.fusion_hook,
        "fusion_hook_errors": fusion_errors,
        "fcw_scale": {
            "enabled": bool(getattr(args, "fcw_scale", False)),
            "rule": (
                {
                    "threshold_s": 3.5,
                    "debounce": 2,
                    "q": 0.5,
                    "r": 0.02,
                    "lead_source": getattr(args, "fcw_lead_source", "lane"),
                }
                if getattr(args, "fcw_scale", False)
                else None
            ),
        },
        "mask_latency_ms": (summary.get("per_model_infer_ms") or {}).get("mask"),
        "speedups": speedups,
    }
    (parallel_dir / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )

    created_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    artifact_names = [
        n
        for n in (
            "parallel/track_frames.jsonl",
            "parallel/lane_frames.jsonl",
            "parallel/lane_ground.jsonl",
            "parallel/track_range_risk.jsonl",
            "parallel/corridor_frames.jsonl",
            "parallel/fcw_frames.jsonl",
            "parallel/report.json",
        )
        if (partial / n).is_file()
    ]
    outputs = {name: sha256(partial / name) for name in artifact_names}
    man = {
        "schema": "perception-run-v1",
        "created_utc": created_utc,
        "git_revision": _git_revision(),
        "input": input_meta,
        "models": models_doc,
        "timing_ms": {
            "wall_fps": round(n_frames / wall_s, 3),
            "mask_p50": ((summary.get("per_model_infer_ms") or {}).get("mask") or {}).get("p50"),
            "mask_p95": ((summary.get("per_model_infer_ms") or {}).get("mask") or {}).get("p95"),
            "corridor_p50": _percentile(list(corridor_ms or []), 50),
            "corridor_p95": _percentile(list(corridor_ms or []), 95),
            "horizon_p50": _percentile(list(horizon_ms or []), 50),
            "horizon_p95": _percentile(list(horizon_ms or []), 95),
        },
        "outputs": outputs,
        "mode": "parallel",
        "every": every,
        "imgsz": int(args.imgsz),
        "conf": (None if args.det_result is None else (det_meta or {}).get("conf")),
        "tracker": (None if args.det_result is None else args.tracker),
        "half": (None if args.det_result is None else (det_meta or {}).get("half")),
        "vehicle_type_mode": (None if vt_meta is None else vt_meta.get("mode")),
        "two_wheeler": getattr(args, "two_wheeler", "on"),
        "corridor": "on" if corridor_active else "off",
        "horizon": horizon_flag,
        "roi_mode": getattr(args, "roi_mode", "tag"),
        "vt_calls": int(vt_calls),
        "vt_skipped": int(vt_skipped),
        "speedups": speedups,
    }
    if not corridor_active:
        man["corridor_reason"] = corridor_reason
    (partial / "run_manifest.json").write_text(
        json.dumps(man, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    partial.replace(out_dir)
    print(f"wrote {n_frames} frames -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_cli())
