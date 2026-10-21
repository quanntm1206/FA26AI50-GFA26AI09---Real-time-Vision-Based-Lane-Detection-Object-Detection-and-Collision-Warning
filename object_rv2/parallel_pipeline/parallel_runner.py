"""Run Lane (UFLD ONNX) + Object (YOLO) + Depth (Depth Anything V2) on the same frames,
sequentially or in parallel, and measure what parallelism actually buys on this machine.

Design (see ../research/RESEARCH_NOTES.md §3):
  frame source -> broadcast (frame_id, timestamp_ns, image) to one worker thread per model
  each worker owns its model/session (no shared state) and its own CUDA stream (torch backends)
  fusion stage joins outputs by frame_id; a result older than --stale-ms is marked stale
  (contract v2: observation >300 ms is stale -> no critical warning)
Work that runs in C++/CUDA (ONNX Runtime run, torch CUDA kernels) can overlap across threads because
those calls release the Python GIL; whether they overlap *on the GPU* is measured, not assumed.

Usage:
  python parallel_runner.py --mode both --source video.mp4 --frames 300 \
      --lane-onnx <ufld-r18.onnx> --yolo <best.pt> --depth depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf \
      --out report.json
  python parallel_runner.py --mode both --dummy --frames 60 --out dummy.json     # no GPU/models needed
"""
from __future__ import annotations

import argparse
import json
import queue
import statistics
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

STALE_MS_DEFAULT = 300.0


@dataclass
class Frame:
    frame_id: int
    timestamp_ns: int
    image: Any  # HxWx3 uint8 RGB numpy array (or None in dummy mode)


@dataclass
class Output:
    model: str
    frame_id: int
    latency_ms: float
    done_ns: int
    payload: Any = None
    error: str | None = None


@dataclass
class Backend:
    name: str
    infer: Callable[[Any], Any]
    close: Callable[[], None] = field(default=lambda: None)
    info: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- backends
def dummy_backend(name: str, ms: float) -> Backend:
    """Simulates a model whose work releases the GIL (like ORT/CUDA calls)."""
    return Backend(name, lambda img: time.sleep(ms / 1000.0) or {"dummy": name})


def lane_backend(onnx_path: str, providers: list[str], require_gpu: bool = True) -> Backend:
    import numpy as np
    import onnxruntime as ort

    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()  # load CUDA/cuDNN from pip nvidia-* packages if present (ORT >= 1.21)
        except Exception:
            pass
    sess = ort.InferenceSession(onnx_path, providers=providers)
    active = sess.get_providers()
    if require_gpu and not any(p in active for p in ("CUDAExecutionProvider", "TensorrtExecutionProvider")):
        # Fail closed: a silent CPU fallback would invalidate any GPU latency claim.
        raise SystemExit(f"lane ONNX is running on {active}, not GPU; fix onnxruntime-gpu/CUDA or pass --allow-cpu-lane")
    inp = sess.get_inputs()[0]
    h, w = (inp.shape[2], inp.shape[3]) if isinstance(inp.shape[2], int) else (288, 800)
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)

    def infer(img):
        import cv2
        x = cv2.resize(img, (w, h)).astype(np.float32) / 255.0
        x = ((x - mean) / std).transpose(2, 0, 1)[None]
        out = sess.run(None, {inp.name: x})[0]
        return {"raw_shape": list(out.shape)}  # decoding to lanes: repo src/adas_baselines/lane (UFLD decoder)

    b = Backend("lane_ufld_onnx", infer)
    b.info = {"onnx_providers_active": active}
    return b


_VN_REMAP_FN = None


def _vn_class_remap():
    """Load ``vn_class_remap`` from the integration runtime (no package install)."""
    global _VN_REMAP_FN
    if _VN_REMAP_FN is None:
        import importlib.util

        path = (
            Path(__file__).resolve().parents[2]
            / "Phân chia"
            / "Integration_Triet_Khang"
            / "runtime"
            / "vn_class_remap.py"
        )
        spec = importlib.util.spec_from_file_location("vn_class_remap", path)
        if spec is None or spec.loader is None:
            raise ImportError("cannot load %s" % path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _VN_REMAP_FN = mod.vn_class_remap
    return _VN_REMAP_FN


def apply_vn_remap(dets: list[dict], enabled: bool | str = True) -> tuple[list[dict], dict]:
    """Remap one frame of detector boxes before they are treated as detections.

    ``enabled`` is ``True``/``"on"`` (both steps), ``False``/``"off"`` (labels unchanged),
    or ``"rider-only"`` (pedestrian->rider only). Off returns copied boxes and zero stats.
    This is the function the object backend calls (no GPU).
    """
    zeros = {"pedestrian_to_rider": 0, "bicycle_to_motorcycle": 0}
    if enabled is True or enabled == "on":
        mode = "on"
    elif enabled is False or enabled == "off":
        mode = "off"
    elif enabled == "rider-only":
        mode = "rider-only"
    else:
        raise ValueError("vn remap mode must be on, off, or rider-only")
    if mode == "off":
        return [dict(d) for d in dets], zeros
    return _vn_class_remap()(dets, bicycle_to_motorcycle=(mode == "on"))


def yolo_result_dets(result) -> list[dict]:
    """Ultralytics predict() boxes -> ``{label, confidence, xyxy}`` for one frame."""
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []
    names = result.names
    dets: list[dict] = []
    for xyxy, conf, cls_i in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist()):
        idx = int(cls_i)
        label = names[idx] if isinstance(names, dict) else names[idx]
        dets.append({
            "label": str(label),
            "confidence": float(conf),
            "xyxy": [float(v) for v in xyxy],
        })
    return dets


def yolo_backend(
    weights: str,
    device: str,
    *,
    vn_remap: bool | str = True,
    remap_stats: dict | None = None,
) -> Backend:
    import numpy as np
    import torch
    from ultralytics import YOLO

    model = YOLO(weights)
    stream = torch.cuda.Stream() if torch.cuda.is_available() else None
    half = torch.cuda.is_available()

    def infer(img):
        bgr = np.ascontiguousarray(img[..., ::-1])  # frames are RGB; Ultralytics treats numpy input as BGR
        if stream is not None:
            with torch.cuda.stream(stream):
                r = model.predict(bgr, imgsz=640, device=device, half=half, verbose=False)[0]
            stream.synchronize()
        else:
            r = model.predict(bgr, imgsz=640, device=device, verbose=False)[0]
        dets, stats = apply_vn_remap(yolo_result_dets(r), vn_remap)
        if remap_stats is not None:
            remap_stats["pedestrian_to_rider"] = int(remap_stats.get("pedestrian_to_rider", 0)) + stats["pedestrian_to_rider"]
            remap_stats["bicycle_to_motorcycle"] = int(remap_stats.get("bicycle_to_motorcycle", 0)) + stats["bicycle_to_motorcycle"]
        return {"boxes": len(dets), "detections": dets}

    return Backend("object_" + Path(weights).stem, infer)


def depth_backend(model_id: str, device: str, impl: str = "direct", size: tuple[int, int] = (644, 364)) -> Backend:
    """Depth Anything V2 metric.
    impl=direct: cv2 resize to `size` (W,H multiples of 14) + ImageNet norm on GPU, FP16, returns the depth map at
                 model resolution (consumers sample it at box/lane points after scaling) - no PIL, no upsampling.
    impl=pipeline: Hugging Face pipeline (PIL pre/post + upsampling to input size) - reference, slower.
    """
    import numpy as np
    import torch

    cuda = torch.cuda.is_available() and device.isdigit()
    dev = torch.device(f"cuda:{device}" if cuda else "cpu")
    dtype = torch.float16 if cuda else torch.float32
    stream = torch.cuda.Stream(device=dev) if cuda else None
    if impl == "pipeline":
        from PIL import Image
        from transformers import pipeline

        pipe = pipeline("depth-estimation", model=model_id, device=dev, dtype=dtype)

        def run(img):
            return list(pipe(Image.fromarray(img))["predicted_depth"].shape)
    else:
        from transformers import AutoModelForDepthEstimation

        w, h = size
        if w % 14 or h % 14:
            raise SystemExit(f"--depth-size {w}x{h}: both must be multiples of 14 (ViT patch size)")
        model = AutoModelForDepthEstimation.from_pretrained(model_id, dtype=dtype).to(dev).eval()
        mean = torch.tensor([0.485, 0.456, 0.406], device=dev, dtype=dtype).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=dev, dtype=dtype).view(1, 3, 1, 1)

        def run(img):
            import cv2
            x = torch.from_numpy(np.ascontiguousarray(cv2.resize(img, (w, h)))).to(dev, non_blocking=True)
            x = (x.permute(2, 0, 1)[None].to(dtype) / 255.0 - mean) / std
            with torch.inference_mode():
                d = model(pixel_values=x).predicted_depth
            return list(d.shape)

    def infer(img):
        if stream is not None:
            with torch.cuda.stream(stream):
                shape = run(img)
            stream.synchronize()
        else:
            shape = run(img)
        return {"depth_shape": shape}

    b = Backend("depth_da2_small", infer)
    b.info = {"depth_impl": impl, "depth_input_wh": list(size) if impl == "direct" else "pipeline-default",
              "dtype": str(dtype)}
    return b


# ----------------------------------------------------------------------------- sources
def frame_source(source: str | None, n: int, dummy: bool):
    if dummy or source is None:
        for i in range(n):
            yield Frame(i, time.monotonic_ns(), None)
        return
    import cv2

    p = Path(source)
    if p.is_dir():
        files = sorted([*p.glob("*.jpg"), *p.glob("*.png")])[:n]
        for i, f in enumerate(files):
            bgr = cv2.imread(str(f))
            if bgr is None:
                raise ValueError(f"unreadable image: {f}")
            img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            yield Frame(i, time.monotonic_ns(), img)
        return
    cap = cv2.VideoCapture(str(p))
    i = 0
    while i < n:
        ok, bgr = cap.read()
        if not ok:
            break
        yield Frame(i, time.monotonic_ns(), cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        i += 1
    cap.release()


def run_one(backend: Backend, fr: Frame) -> Output:
    t = time.perf_counter()
    try:
        payload, err = backend.infer(fr.image), None
    except Exception as exc:  # fail-closed: error recorded, fusion marks frame degraded
        payload, err = None, f"{type(exc).__name__}: {exc}"[:300]
    return Output(backend.name, fr.frame_id, (time.perf_counter() - t) * 1000, time.monotonic_ns(), payload, err)


# ----------------------------------------------------------------------------- scheduling helpers
def due(backend: Backend, frame_index: int, every: dict[str, int]) -> bool:
    """Multi-rate scheduling: a backend with every=N runs on frames 0, N, 2N, ... and is reused in between."""
    return frame_index % max(1, every.get(backend.name, 1)) == 0


def pace(start_ns: int, index: int, fps: float) -> int:
    """Block until the camera would deliver frame `index`; return its capture timestamp."""
    if fps <= 0:
        return time.monotonic_ns()
    target = start_ns + int(index * 1e9 / fps)
    delay = (target - time.monotonic_ns()) / 1e9
    if delay > 0:
        time.sleep(delay)
    return target


class Fusion:
    """Joins outputs per frame; reuses the latest output of models skipped by multi-rate scheduling."""

    def __init__(self, names: list[str], stale_ms: float):
        self.names, self.stale_ms = names, stale_ms
        self.latest: dict[str, tuple[Output, int]] = {}  # model -> (output, capture_ns of its source frame)
        self.records: list[dict] = []

    def complete(self, fr: Frame, fresh: list[Output]) -> dict:
        now = time.monotonic_ns()
        for o in fresh:
            self.latest[o.model] = (o, fr.timestamp_ns)
        per, reasons = {}, []
        for name in self.names:
            if name not in self.latest:
                per[name] = {"latency_ms": None, "error": "NO_OUTPUT_YET", "age_ms": None, "reused": False}
                reasons.append(f"{name.upper()}_MISSING")
                continue
            o, src_capture = self.latest[name]
            age_ms = (now - src_capture) / 1e6  # how old the information is at fusion time
            reused = o.frame_id != fr.frame_id
            per[name] = {"latency_ms": None if reused else round(o.latency_ms, 3), "error": o.error,
                         "age_ms": round(age_ms, 3), "reused": reused}
            if o.error:
                reasons.append(f"{name.upper()}_ERROR")
            if age_ms > self.stale_ms:
                reasons.append(f"{name.upper()}_STALE")
        rec = {"frame_id": fr.frame_id, "e2e_ms": round((now - fr.timestamp_ns) / 1e6, 3), "models": per,
               "status": "ok" if not reasons else "degraded", "reason_codes": sorted(set(reasons))}
        self.records.append(rec)
        return rec


# ----------------------------------------------------------------------------- runners
def camera_index(start_ns: int, fps: float) -> int:
    """Index of the newest frame a live camera has delivered by now."""
    return int((time.monotonic_ns() - start_ns) * fps / 1e9)


def run_sequential(backends: list[Backend], frames: list[Frame], stale_ms: float = STALE_MS_DEFAULT,
                   fps: float = 0.0, every: dict[str, int] | None = None, max_inflight: int = 0,
                   dropped: list[int] | None = None) -> list[dict]:
    """max_inflight > 0 with fps > 0 = live policy: frames the camera already replaced while we were busy are dropped."""
    every = every or {}
    fusion = Fusion([b.name for b in backends], stale_ms)
    start = time.monotonic_ns()
    for i, fr in enumerate(frames):
        if max_inflight > 0 and fps > 0 and camera_index(start, fps) > i:
            if dropped is not None:
                dropped.append(fr.frame_id)
            continue
        fr.timestamp_ns = pace(start, i, fps)
        fusion.complete(fr, [run_one(b, fr) for b in backends if due(b, i, every)])
    return fusion.records


def run_parallel(backends: list[Backend], frames: list[Frame], stale_ms: float = STALE_MS_DEFAULT,
                 fps: float = 0.0, every: dict[str, int] | None = None, max_inflight: int = 0,
                 dropped: list[int] | None = None) -> list[dict]:
    """max_inflight > 0 = admission control: a new frame is dropped while that many frames are still unfused."""
    every = every or {}
    inboxes = {b.name: queue.Queue(maxsize=2) for b in backends}
    results: queue.Queue = queue.Queue()

    def worker(b: Backend):
        while True:
            fr = inboxes[b.name].get()
            if fr is None:
                return
            results.put(run_one(b, fr))

    threads = [threading.Thread(target=worker, args=(b,), daemon=True, name=b.name) for b in backends]
    for th in threads:
        th.start()
    fusion = Fusion([b.name for b in backends], stale_ms)
    expected: dict[int, int] = {}
    arrived: dict[int, list[Output]] = {}
    by_id = {fr.frame_id: fr for fr in frames}
    admitted: list[int] = []  # frame ids actually sent to models, in order
    state = {"next": 0}  # fuse strictly in admission order so reuse of skipped models stays causal

    def try_fuse():
        while state["next"] < len(admitted):
            fid = admitted[state["next"]]
            if len(arrived.get(fid, [])) < expected[fid]:
                return
            fusion.complete(by_id[fid], arrived.pop(fid, []))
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

    def wait_for_camera(index: int) -> int:
        """Like pace(), but keeps fusing finished outputs while waiting so e2e is not inflated by the sleep."""
        if fps <= 0:
            return time.monotonic_ns()
        target = start + int(index * 1e9 / fps)
        while (remaining := (target - time.monotonic_ns()) / 1e9) > 0:
            drain(block=True, timeout=min(remaining, 0.005))
        return target

    start = time.monotonic_ns()
    for i, fr in enumerate(frames):  # pipelined: frame k+1 starts on a free model while frame k finishes elsewhere
        fr.timestamp_ns = wait_for_camera(i)
        while drain(block=False):
            pass
        if max_inflight > 0 and len(admitted) - state["next"] >= max_inflight:
            if dropped is not None:
                dropped.append(fr.frame_id)
            continue
        targets = [b for b in backends if due(b, i, every)]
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


def fuse(fr: Frame, outs: list[Output], stale_ms: float = STALE_MS_DEFAULT) -> dict:
    """Single-frame fusion without reuse (for callers/tests that fuse one frame)."""
    return Fusion([o.model for o in outs], stale_ms).complete(fr, outs)


def summarize(fused: list[dict], wall_s: float) -> dict:
    def stats(vals):
        s = sorted(v for v in vals if v is not None)
        if not s:
            return None
        q = lambda p: s[min(len(s) - 1, int(round(p * (len(s) - 1))))]
        return {"p50": round(q(0.5), 3), "p95": round(q(0.95), 3), "mean": round(statistics.fmean(s), 3), "n": len(s)}

    models = sorted({m for r in fused for m in r["models"]})
    reasons: dict[str, int] = {}
    for r in fused:
        for c in r["reason_codes"]:
            reasons[c] = reasons.get(c, 0) + 1
    return {"frames": len(fused), "wall_s": round(wall_s, 3),
            "throughput_fps": round(len(fused) / wall_s, 2) if wall_s else None,
            "e2e_ms_from_capture": stats([r["e2e_ms"] for r in fused]),
            "per_model_infer_ms": {m: stats([r["models"][m]["latency_ms"] for r in fused]) for m in models},
            "per_model_age_ms": {m: stats([r["models"][m]["age_ms"] for r in fused]) for m in models},
            "degraded_frames": sum(r["status"] != "ok" for r in fused), "reason_counts": reasons}


def gpu_peak_mb() -> float | None:
    try:
        import torch
        return round(torch.cuda.max_memory_allocated() / 1e6, 1) if torch.cuda.is_available() else None
    except ImportError:
        return None


def parse_every(items: list[str]) -> dict[str, int]:
    out = {}
    for it in items:
        name, n = it.split("=")
        if int(n) < 1:
            raise SystemExit(f"--every {it}: N must be >= 1")
        out[name] = int(n)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["sequential", "parallel", "both"], default="both")
    ap.add_argument("--source", help="video file or image folder")
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--source-fps", type=float, default=0.0,
                    help="0 = as fast as possible (throughput test); e.g. 30 = live camera pacing")
    ap.add_argument("--every", nargs="*", default=[], metavar="MODEL=N",
                    help="multi-rate: run MODEL every N frames, reuse its latest output in between (e.g. depth_da2_small=3)")
    ap.add_argument("--lane-onnx")
    ap.add_argument("--yolo")
    ap.add_argument("--depth", default="depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf")
    ap.add_argument("--device", default="0")
    ap.add_argument("--stale-ms", type=float, default=STALE_MS_DEFAULT)
    ap.add_argument("--max-inflight", type=int, default=0,
                    help="live policy: drop new frames while this many are unfinished (0 = queue every frame)")
    ap.add_argument("--depth-impl", choices=["direct", "pipeline"], default="direct")
    ap.add_argument("--depth-size", default="644x364", help="WxH for --depth-impl direct, multiples of 14")
    ap.add_argument("--allow-cpu-lane", action="store_true", help="permit ONNX CPU fallback (results then not GPU)")
    ap.add_argument("--dummy", action="store_true", help="fake models (lane 8 ms, object 10 ms, depth 25 ms)")
    ap.add_argument("--vn-remap", choices=("on", "off", "rider-only"), default="on",
                    help="VN class remap before boxes are emitted (default on). "
                         "rider-only keeps pedestrian->rider and skips bicycle->motorcycle; use it with D4 weights")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    every = parse_every(a.every)

    remap_stats = {"pedestrian_to_rider": 0, "bicycle_to_motorcycle": 0}
    vn_mode = a.vn_remap
    if a.dummy:
        backends = [dummy_backend("lane", 8), dummy_backend("object", 10), dummy_backend("depth", 25)]
    else:
        if not (a.lane_onnx and a.yolo):
            raise SystemExit("--lane-onnx and --yolo are required unless --dummy")
        dw, dh = (int(v) for v in a.depth_size.lower().split("x"))
        backends = [lane_backend(a.lane_onnx, ["CUDAExecutionProvider", "CPUExecutionProvider"], not a.allow_cpu_lane),
                    yolo_backend(a.yolo, a.device, vn_remap=vn_mode, remap_stats=remap_stats),
                    depth_backend(a.depth, a.device, a.depth_impl, (dw, dh))]
    unknown = set(every) - {b.name for b in backends}
    if unknown:
        raise SystemExit(f"--every names unknown models: {sorted(unknown)}; known: {[b.name for b in backends]}")
    frames = list(frame_source(a.source, a.frames + a.warmup, a.dummy))
    if len(frames) <= a.warmup:
        raise SystemExit("not enough frames")
    for fr in frames[: a.warmup]:
        for b in backends:
            run_one(b, fr)
    frames = frames[a.warmup:]
    report = {"schema": "object-rv2-parallel-v3", "dummy": a.dummy, "models": [b.name for b in backends],
              "backend_info": {b.name: b.info for b in backends}, "stale_ms": a.stale_ms,
              "source_fps": a.source_fps, "every": every, "max_inflight": a.max_inflight,
              "vn_remap": a.vn_remap, "vn_remap_stats": remap_stats, "runs": {}}
    for mode in (["sequential", "parallel"] if a.mode == "both" else [a.mode]):
        dropped: list[int] = []
        t = time.perf_counter()
        runner = run_sequential if mode == "sequential" else run_parallel
        fused = runner(backends, frames, a.stale_ms, a.source_fps, every, a.max_inflight, dropped)
        report["runs"][mode] = summarize(fused, time.perf_counter() - t)
        report["runs"][mode]["dropped_frames"] = len(dropped)
        report["runs"][mode]["offered_frames"] = len(frames)
    if len(report["runs"]) == 2:
        s, p = report["runs"]["sequential"], report["runs"]["parallel"]
        report["speedup_throughput"] = round(p["throughput_fps"] / s["throughput_fps"], 3)
    report["gpu_peak_allocated_mb_torch"] = gpu_peak_mb()
    for b in backends:
        b.close()
    a.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
