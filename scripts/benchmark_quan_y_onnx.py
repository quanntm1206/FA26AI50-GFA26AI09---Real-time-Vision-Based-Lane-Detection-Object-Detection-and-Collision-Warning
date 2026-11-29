"""Y3 same-frame GPU timing of three frozen ONNX detectors, no disk I/O timed."""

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
from PIL import Image

from scripts.export_quan_lane_onnx import (
    _load_clrnet, _load_laneatt, _load_ufld, _preprocess_image, _sha256, linux_path,
)
from scripts.quan_y_laneatt_coordinates import filter_official_writer_points
from scripts.quan_x_ego_selector import coordinates_in_original_image


def percentile(values: list[float], fraction: float) -> float:
    return float(np.percentile(values, fraction * 100))


def preprocess_bgr(model: str, bgr: np.ndarray, meta: dict) -> np.ndarray:
    size = (meta["input_resolution"]["width"], meta["input_resolution"]["height"])
    if model == "ufld":
        resized = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).resize(
            size, Image.Resampling.BILINEAR)
        array = np.asarray(resized, dtype=np.float32) / 255.0
        mean = np.asarray((0.485, 0.456, 0.406), dtype=np.float32).reshape(1, 1, 3)
        std = np.asarray((0.229, 0.224, 0.225), dtype=np.float32).reshape(1, 1, 3)
        array = (array - mean) / std
    else:
        array = bgr[int(meta["crop_top_px"]):] if model == "clrnet" else bgr
        array = cv2.resize(array, size).astype(np.float32) / 255.0
    return np.ascontiguousarray(array.transpose(2, 0, 1)[None])


def run(protocol_path: Path, project_root: Path, data_root: Path,
        output_dir: Path) -> dict:
    import onnxruntime as ort
    import torch

    if os.name != "posix" or output_dir.exists():
        raise RuntimeError("Y benchmark requires WSL and new run_id")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    inventory_path = linux_path(protocol["model_inventory"]["path"])
    if _sha256(inventory_path) != protocol["model_inventory"]["sha256"]:
        raise RuntimeError("Y benchmark inventory hash mismatch")
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    frames = []
    frame_paths = []
    for source in ("Town04_road5", "Town05_road19"):
        item = protocol["development_sources"][source]["capture"]
        path = linux_path(item["path"])
        if _sha256(path) != item["sha256"]:
            raise RuntimeError("Y benchmark capture hash mismatch")
        capture = json.loads(path.read_text(encoding="utf-8"))
        for row in capture["rows"]:
            rgb_path = path.parent / (row["sample_id"] + "_rgb.png")
            if _sha256(rgb_path) != row["files"][rgb_path.name]:
                raise RuntimeError("Y benchmark RGB hash mismatch")
            bgr = cv2.imread(str(rgb_path))
            if bgr is None:
                raise RuntimeError("Y benchmark RGB decode failed")
            frames.append(bgr)
            frame_paths.append(rgb_path)
    if len(frames) != 60:
        raise RuntimeError("Y benchmark frame coverage mismatch")
    results = {}
    for model in ("clrnet", "ufld", "laneatt"):
        item = next(x for x in inventory["models"] if x["model"] == model)
        export_path = linux_path(item["export_report"]["path"])
        if _sha256(export_path) != item["export_report"]["sha256"]:
            raise RuntimeError("Y benchmark export hash mismatch")
        export = json.loads(export_path.read_text(encoding="utf-8"))
        onnx_path = Path(export["export"]["onnx_path"])
        checkpoint, config = Path(export["checkpoint"]), Path(export["config"])
        for path, digest in ((onnx_path, export["export"]["onnx_sha256"]),
                             (checkpoint, export["checkpoint_sha256"]),
                             (config, export["config_sha256"])):
            if _sha256(path) != digest:
                raise RuntimeError("Y benchmark frozen model hash mismatch")
        if model == "clrnet":
            loaded, _, _, decode, meta = _load_clrnet(
                project_root, data_root, checkpoint, config)
        elif model == "ufld":
            loaded, _, _, decode, meta = _load_ufld(project_root, checkpoint, config)
        else:
            loaded, _, _, decode, meta = _load_laneatt(project_root, checkpoint, config)
        del loaded
        if meta != export["preprocess_decoder_contract"]:
            raise RuntimeError("Y benchmark decoder metadata drift")
        for path, bgr in zip(frame_paths[:1], frames[:1]):
            if not np.allclose(preprocess_bgr(model, bgr, meta),
                               _preprocess_image(model, path, meta), rtol=0, atol=1e-6):
                raise RuntimeError("Y benchmark preprocessing parity mismatch")
        session = ort.InferenceSession(str(onnx_path), providers=[
            "CUDAExecutionProvider", "CPUExecutionProvider"])
        if session.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError("Y benchmark GPU provider unavailable")
        def step(bgr: np.ndarray) -> dict:
            t0 = time.perf_counter_ns()
            tensor = preprocess_bgr(model, bgr, meta)
            t1 = time.perf_counter_ns()
            output = session.run(None, {session.get_inputs()[0].name: tensor})
            t2 = time.perf_counter_ns()
            lanes = decode(output)
            invalid = 0
            dropped = 0
            for lane in lanes:
                points = np.asarray(lane, dtype=np.float64)
                if model == "laneatt":
                    points, count = filter_official_writer_points(
                        points, width=bgr.shape[1], height=bgr.shape[0])
                    dropped += count
                if len(points) >= 2 and not coordinates_in_original_image(
                        points, bgr.shape[1], bgr.shape[0]):
                    invalid += 1
            t3 = time.perf_counter_ns()
            return {"preprocess_ms": (t1-t0)/1e6,
                    "inference_ms": (t2-t1)/1e6,
                    "postprocess_ms": (t3-t2)/1e6,
                    "total_ms": (t3-t0)/1e6,
                    "invalid_lanes": invalid, "dropped_points": dropped}
        for frame in frames[:20]:
            step(frame)
        samples = [step(frame) for frame in frames]
        totals = [x["total_ms"] for x in samples]
        results[model] = {"export_report_sha256": _sha256(export_path),
                          "samples": samples, "mean_total_ms": statistics.mean(totals),
                          "p50_total_ms": percentile(totals, .5),
                          "p95_total_ms": percentile(totals, .95),
                          "fps_from_mean_total": 1000/statistics.mean(totals),
                          "invalid_lanes_total": sum(x["invalid_lanes"] for x in samples),
                          "laneatt_dropped_points_total": sum(x["dropped_points"]
                                                                  for x in samples)}
    output_dir.mkdir(parents=True)
    report = {"schema": "quan-y3-frozen-onnx-gpu-runtime-v1",
              "status": "TIMING_COMPLETE",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "protocol_sha256": _sha256(protocol_path),
              "script_sha256": _sha256(Path(__file__)),
              "environment": {"platform": platform.platform(),
                              "python": platform.python_version(),
                              "opencv": cv2.__version__, "onnxruntime": ort.__version__,
                              "torch": torch.__version__,
                              "gpu": torch.cuda.get_device_name(0),
                              "batch_size": 1},
              "protocol": "60 preloaded RGB frames; no disk I/O timed; 20 warm-up; native model resolution; preprocess/ORT/official decoder timed",
              "results": results, "warning_enabled": False}
    with (output_dir / "runtime.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.protocol, args.project_root, args.data_root, args.output_dir)
    print(json.dumps({model: {k: v for k, v in row.items()
                              if k in ("p50_total_ms", "p95_total_ms", "invalid_lanes_total")}
                      for model, row in result["results"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
