"""W4 in-memory CPU timing of frozen HSV and contrast16 RGB sidecar pipelines."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import platform
from pathlib import Path
import statistics
import time

import cv2
import numpy as np
from PIL import Image

from scripts.associate_quan_rgb_proposals import CausalRgbSelector
from scripts.filter_quan_rgb_road_context import calibrate_road_context, score_candidate_context
from scripts.infer_quan_rgb_paint_candidates import extract_candidates
from scripts.infer_quan_rgb_relative_contrast import extract_relative_candidates
from scripts.validate_quan_carla_roadline_dynamic import sha


def percentile(values: list[float], fraction: float) -> float:
    sorted_values = sorted(values)
    index = (len(sorted_values) - 1) * fraction
    lower = int(index)
    upper = min(lower + 1, len(sorted_values) - 1)
    return sorted_values[lower] * (upper - index) + sorted_values[upper] * (index - lower)


def benchmark(capture_path: Path, output_dir: Path) -> dict:
    if output_dir.exists():
        raise RuntimeError("output dir exists; use new run_id")
    capture = json.loads(capture_path.read_text(encoding="utf-8-sig"))
    if (capture.get("status") != "CAPTURE_COMPLETE"
            or capture.get("frame_count") != 30
            or capture.get("route", {}).get("road_id") != 37
            or capture.get("seed") != 317):
        raise RuntimeError("W3 capture scope mismatch")
    frames = []
    for index, frame in enumerate(capture["rows"]):
        image_path = capture_path.parent / (frame["sample_id"] + "_rgb.png")
        if frame["frame_index"] != index or sha(image_path) != frame["files"][image_path.name]:
            raise RuntimeError("capture RGB hash mismatch")
        frames.append((np.asarray(Image.open(image_path).convert("RGB")), frame["timestamp_ns"]))
    results = {}
    for method in ("frozen_hsv", "contrast16"):
        calibration = calibrate_road_context(frames[0][0])
        # Warm-up is untimed and state is reset before each measured pass.
        warm_selector = CausalRgbSelector()
        for rgb, timestamp in frames[:20]:
            bgr = rgb[:, :, ::-1].copy()
            candidates = (extract_candidates(bgr) if method == "frozen_hsv"
                          else extract_relative_candidates(bgr, threshold=16))
            accepted = [c for c in candidates
                        if score_candidate_context(rgb, c, calibration)["accepted"]]
            warm_selector.select(accepted, timestamp_ns=timestamp, image_width=rgb.shape[1])
        passes = []
        for repetition in range(2):
            selector = CausalRgbSelector()
            samples = []
            for rgb, timestamp in frames:
                t0 = time.perf_counter_ns()
                bgr = rgb[:, :, ::-1].copy()
                t1 = time.perf_counter_ns()
                candidates = (extract_candidates(bgr) if method == "frozen_hsv"
                              else extract_relative_candidates(bgr, threshold=16))
                t2 = time.perf_counter_ns()
                accepted = [c for c in candidates
                            if score_candidate_context(rgb, c, calibration)["accepted"]]
                selector.select(accepted, timestamp_ns=timestamp, image_width=rgb.shape[1])
                t3 = time.perf_counter_ns()
                samples.append({"preprocess_ms": (t1 - t0) / 1e6,
                                "proposal_ms": (t2 - t1) / 1e6,
                                "context_association_ms": (t3 - t2) / 1e6,
                                "total_ms": (t3 - t0) / 1e6})
            passes.append({"repetition": repetition, "samples": samples})
        totals = [sample["total_ms"] for run in passes for sample in run["samples"]]
        results[method] = {"passes": passes, "mean_total_ms": statistics.mean(totals),
                           "p50_total_ms": percentile(totals, .5),
                           "p95_total_ms": percentile(totals, .95),
                           "fps_from_mean_total": 1000 / statistics.mean(totals),
                           "median_by_pass_ms": [percentile([s["total_ms"] for s in run["samples"]], .5)
                                                 for run in passes]}
    output_dir.mkdir(parents=True)
    report = {"schema": "quan-w4-cpu-rgb-timing-v1", "status": "TIMING_COMPLETE",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "capture_sha256": sha(capture_path), "script_sha256": sha(Path(__file__)),
              "environment": {"platform": platform.platform(), "python": platform.python_version(),
                              "opencv": cv2.__version__, "numpy": np.__version__,
                              "resolution_hw": list(frames[0][0].shape[:2]),
                              "device": "CPU", "batch_size": 1},
              "protocol": "in-memory RGB; no disk I/O in timed section; 20 warm-up frames; 2x30 measured frames per method; separate causal selector per pass; frame-0 calibration before timing",
              "results": results, "claim_scope": "same-process CPU diagnostic, not neural GPU apples-to-apples",
              "warning_enabled": False}
    (output_dir / "runtime.json").write_text(json.dumps(
        report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = benchmark(args.capture, args.output_dir)
    print(json.dumps({name: {k: value for k, value in row.items() if k != "passes"}
                      for name, row in result["results"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
