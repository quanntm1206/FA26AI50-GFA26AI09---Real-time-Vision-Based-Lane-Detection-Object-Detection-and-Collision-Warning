"""Frozen RGB-only Z2 model inference on two previously-seen Y development episodes."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import statistics
import time

import cv2
import numpy as np
import torch

from scripts.export_quan_lane_onnx import linux_path
from scripts.quan_x_ego_selector import coordinates_in_original_image
from scripts.quan_z_roadline_decoder_v2 import decode_proposals
from scripts.quan_z_roadline_model import SmallUNet
from scripts.validate_quan_carla_roadline_dynamic import sha


def _tensor(bgr: np.ndarray) -> torch.Tensor:
    rgb = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (800, 288),
                     interpolation=cv2.INTER_AREA)
    array = np.ascontiguousarray(rgb.transpose(2, 0, 1)).astype(np.float32) / 255
    return torch.from_numpy(array[None]).cuda()


def infer(selection_path: Path, validation_lock_path: Path, y0_path: Path,
          output_dir: Path) -> dict:
    if os.name != "posix" or output_dir.exists() or not torch.cuda.is_available():
        raise RuntimeError("Z3 inference requires WSL/GPU/new run_id")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    vlock = json.loads(validation_lock_path.read_text(encoding="utf-8"))
    y0 = json.loads(y0_path.read_text(encoding="utf-8"))
    if (selection.get("status") != "VALIDATION_SELECTED_CHECKPOINT_FROZEN"
            or selection.get("checkpoint_frozen") is not True
            or selection.get("lock_sha256") != sha(validation_lock_path)
            or selection.get("decoder_sha256") != sha(Path(__file__).with_name(
                "quan_z_roadline_decoder_v2.py"))
            or y0.get("schema") != "quan-y0-proposal-recall-protocol-v1"):
        raise RuntimeError("Z3 frozen predictor source mismatch")
    chosen = selection["selection"]
    checkpoint = next(item for item in vlock["checkpoints"]
                      if item["epoch"] == chosen["epoch"])
    checkpoint_path = linux_path(checkpoint["path"])
    if (sha(checkpoint_path) != chosen["checkpoint_sha256"]
            or sha(checkpoint_path) != checkpoint["sha256"]):
        raise RuntimeError("Z3 frozen checkpoint hash mismatch")
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if state["epoch"] != chosen["epoch"] or state["seed"] != 17:
        raise RuntimeError("Z3 checkpoint metadata mismatch")
    model = SmallUNet().cuda().eval()
    model.load_state_dict(state["model"], strict=True)
    images = []
    for source in ("Town04_road5", "Town05_road19"):
        source_item = y0["development_sources"][source]["capture"]
        capture_path = linux_path(source_item["path"])
        if sha(capture_path) != source_item["sha256"]:
            raise RuntimeError("Z3 capture hash mismatch")
        capture = json.loads(capture_path.read_text(encoding="utf-8"))
        if capture.get("frame_count") != 30:
            raise RuntimeError("Z3 development episode frame mismatch")
        for index, frame in enumerate(capture["rows"]):
            rgb_path = capture_path.parent / (frame["sample_id"] + "_rgb.png")
            if (frame["frame_index"] != index
                    or sha(rgb_path) != frame["files"][rgb_path.name]):
                raise RuntimeError("Z3 RGB/frame hash mismatch")
            bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
            if bgr is None or bgr.shape[:2] != (590, 1640):
                raise RuntimeError("Z3 RGB decode/shape mismatch")
            images.append((source, frame, rgb_path, bgr))
    if len(images) != 60:
        raise RuntimeError("Z3 image coverage mismatch")
    with torch.no_grad():
        for _, _, _, bgr in images[:20]:
            model(_tensor(bgr))
        torch.cuda.synchronize()
    output_dir.mkdir(parents=True)
    rows = []
    invalid = []
    times = []
    for source, frame, rgb_path, bgr in images:
        t0 = time.perf_counter_ns()
        tensor = _tensor(bgr)
        t1 = time.perf_counter_ns()
        with torch.no_grad():
            probability = torch.sigmoid(model(tensor))[0, 0].cpu().numpy()
        torch.cuda.synchronize()
        t2 = time.perf_counter_ns()
        candidates = decode_proposals(probability, threshold=chosen["threshold"])
        bad = [index for index, item in enumerate(candidates)
               if not coordinates_in_original_image(
                   np.asarray(item["pixel_points"]), 1640, 590)]
        if bad:
            invalid.append((source, frame["frame_index"]))
            candidates = []
        t3 = time.perf_counter_ns()
        sample = frame["sample_id"]
        record = {"schema": "quan-z3-rgb-roadline-proposals-v1",
                  "source": source, "sample_id": sample,
                  "frame_index": frame["frame_index"],
                  "timestamp_ns": frame["timestamp_ns"],
                  "source_rgb_sha256": sha(rgb_path),
                  "candidate_count": len(candidates),
                  "candidates": candidates,
                  "coordinate_status": "INVALID_ABSTAIN" if bad else "VALID",
                  "numeric_ready": False, "warning_enabled": False}
        directory = output_dir / source
        directory.mkdir(exist_ok=True)
        path = directory / (sample + ".json")
        with path.open("x", encoding="utf-8") as stream:
            json.dump(record, stream, allow_nan=False)
            stream.write("\n")
        timing = {"preprocess_ms": (t1-t0)/1e6, "model_ms": (t2-t1)/1e6,
                  "decode_ms": (t3-t2)/1e6, "total_ms": (t3-t0)/1e6}
        times.append(timing)
        rows.append({"source": source, "sample_id": sample,
                     "frame_index": frame["frame_index"],
                     "prediction_path": str(path), "prediction_sha256": sha(path),
                     "timing": timing})
    totals = [t["total_ms"] for t in times]
    report = {"schema": "quan-z3-rgb-roadline-development-inference-v1",
              "status": "PREDICTION_COMPLETE" if not invalid else "INCOMPLETE_COORDINATES",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "claim_scope": "previously-seen CARLA development, RGB-only predictor",
              "selection_sha256": sha(selection_path),
              "validation_lock_sha256": sha(validation_lock_path),
              "y0_sha256": sha(y0_path),
              "checkpoint_sha256": checkpoint["sha256"],
              "decoder_sha256": selection["decoder_sha256"],
              "script_sha256": sha(Path(__file__)),
              "record_count": len(rows), "invalid_frames": invalid,
              "rows": rows,
              "runtime": {"protocol": "batch 1; 20 warm-up; 60 preloaded RGB frames; no disk I/O timed",
                          "p50_total_ms": float(np.percentile(totals, 50)),
                          "p95_total_ms": float(np.percentile(totals, 95)),
                          "mean_total_ms": statistics.mean(totals),
                          "peak_vram_bytes": torch.cuda.max_memory_allocated()},
              "predictor_inputs": ["RGB"],
              "predictor_excluded_inputs": ["map", "semantic", "pose", "depth", "legal labels"],
              "warning_enabled": False}
    (output_dir / "inference_manifest.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--validation-lock", type=Path, required=True)
    parser.add_argument("--y0", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = infer(args.selection, args.validation_lock, args.y0, args.output_dir)
    print(json.dumps({"status": result["status"], "record_count": result["record_count"],
                      "runtime": result["runtime"]}))
    return 0 if result["status"] == "PREDICTION_COMPLETE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
