"""X4 frozen CLRNet ONNX + nearest-center GPU timing on road9 RGB."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import statistics
import time

import cv2
import numpy as np

from scripts.benchmark_quan_w3_methods import percentile
from scripts.export_quan_lane_onnx import _load_clrnet, _sha256
from scripts.quan_x_ego_selector import coordinates_in_original_image, select_nearest_center


def benchmark(export_path: Path, validation_path: Path, capture_path: Path,
              project_root: Path, data_root: Path, output_dir: Path) -> dict:
    import onnxruntime as ort
    import torch

    if os.name != "posix" or output_dir.exists():
        raise RuntimeError("WSL/Linux required and output run_id must be new")
    export = json.loads(export_path.read_text(encoding="utf-8"))
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    if (export.get("model") != "clrnet" or export.get("status") != "success"
            or validation.get("status") != "pass" or capture.get("frame_count") != 30
            or capture.get("route", {}).get("road_id") != 9
            or capture.get("seed") != 431):
        raise RuntimeError("X4 frozen comparator source mismatch")
    onnx_path = Path(export["export"]["onnx_path"])
    if _sha256(onnx_path) != export["export"]["onnx_sha256"]:
        raise RuntimeError("frozen ONNX hash mismatch")
    checkpoint, config = Path(export["checkpoint"]), Path(export["config"])
    loaded, _, _, decode, metadata = _load_clrnet(project_root, data_root, checkpoint, config)
    del loaded
    if metadata != export["preprocess_decoder_contract"]:
        raise RuntimeError("decoder metadata drift")
    session = ort.InferenceSession(str(onnx_path), providers=[
        "CUDAExecutionProvider", "CPUExecutionProvider"])
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("CUDA provider unavailable")
    frames = []
    for index, frame in enumerate(capture["rows"]):
        path = capture_path.parent / (frame["sample_id"] + "_rgb.png")
        if frame["frame_index"] != index or _sha256(path) != frame["files"][path.name]:
            raise RuntimeError("capture RGB hash mismatch")
        array = cv2.imread(str(path))
        if array is None:
            raise RuntimeError("RGB decode failed")
        frames.append(array)

    def step(bgr: np.ndarray) -> dict:
        t0 = time.perf_counter_ns()
        cropped = bgr[int(metadata["crop_top_px"]):]
        tensor = cv2.resize(cropped, (
            metadata["input_resolution"]["width"],
            metadata["input_resolution"]["height"])).astype(np.float32) / 255.0
        tensor = np.ascontiguousarray(tensor.transpose(2, 0, 1)[None])
        t1 = time.perf_counter_ns()
        outputs = session.run(None, {session.get_inputs()[0].name: tensor})
        t2 = time.perf_counter_ns()
        lanes = decode(outputs)
        t3 = time.perf_counter_ns()
        candidates = []
        for lane in lanes:
            points = np.asarray(lane, dtype=float)
            if not coordinates_in_original_image(points, bgr.shape[1], bgr.shape[0]):
                raise RuntimeError("X4 decoder coordinate contract fail")
            candidates.append({"pixel_points": points.tolist()})
        select_nearest_center(candidates, width=bgr.shape[1], height=bgr.shape[0],
                              ambiguity_margin_px=20)
        t4 = time.perf_counter_ns()
        return {"preprocess_ms": (t1 - t0) / 1e6,
                "inference_ms": (t2 - t1) / 1e6,
                "postprocess_ms": (t3 - t2) / 1e6,
                "selector_ms": (t4 - t3) / 1e6,
                "total_ms": (t4 - t0) / 1e6}

    for frame in frames[:20]:
        step(frame)
    passes = []
    for repetition in range(2):
        passes.append({"repetition": repetition,
                       "samples": [step(frame) for frame in frames]})
    totals = [sample["total_ms"] for run in passes for sample in run["samples"]]
    output_dir.mkdir(parents=True)
    report = {"schema": "quan-x4-clrnet-onnx-selector-gpu-timing-v1",
              "status": "TIMING_COMPLETE", "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "export_report_sha256": _sha256(export_path),
              "validation_report_sha256": _sha256(validation_path),
              "capture_sha256": _sha256(capture_path),
              "script_sha256": _sha256(Path(__file__)),
              "environment": {"platform": platform.platform(), "python": platform.python_version(),
                              "opencv": cv2.__version__, "numpy": np.__version__,
                              "onnxruntime": ort.__version__, "torch": torch.__version__,
                              "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                              "provider": session.get_providers(),
                              "resolution_hw": list(frames[0].shape[:2]), "batch_size": 1},
              "protocol": "in-memory BGR; no disk I/O in timed section; 20 warm-up; 2x30 images; crop+resize/ORT inference/official decoder/nearest-center selector separately timed",
              "passes": passes, "mean_total_ms": statistics.mean(totals),
              "p50_total_ms": percentile(totals, .5),
              "p95_total_ms": percentile(totals, .95),
              "fps_from_mean_total": 1000 / statistics.mean(totals),
              "median_by_pass_ms": [percentile([x["total_ms"] for x in run["samples"]], .5)
                                    for run in passes],
              "claim_scope": "WSL GPU diagnostic; do not compare numerically as same-device CPU sidecar benchmark",
              "warning_enabled": False}
    (output_dir / "runtime.json").write_text(json.dumps(
        report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("export-report", "validation-report", "capture-report",
                 "project-root", "data-root", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = benchmark(args.export_report, args.validation_report, args.capture_report,
                       args.project_root, args.data_root, args.output_dir)
    print(json.dumps({k: result[k] for k in (
        "status", "mean_total_ms", "p50_total_ms", "p95_total_ms",
        "fps_from_mean_total", "median_by_pass_ms")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
