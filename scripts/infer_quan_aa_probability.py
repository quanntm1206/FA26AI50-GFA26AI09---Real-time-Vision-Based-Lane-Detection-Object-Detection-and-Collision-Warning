"""Infer frozen Z checkpoint RGB-only probabilities for AA validation."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from scripts.export_quan_lane_onnx import linux_path
from scripts.quan_z_roadline_model import SmallUNet
from scripts.validate_quan_carla_roadline_dynamic import sha


def _tensor(bgr: np.ndarray) -> torch.Tensor:
    rgb = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (800, 288),
                     interpolation=cv2.INTER_AREA)
    arr = np.ascontiguousarray(rgb.transpose(2, 0, 1)).astype(np.float32) / 255
    return torch.from_numpy(arr[None]).cuda()


def infer(selection_path: Path, lock_path: Path, quality_path: Path,
          output_dir: Path) -> dict:
    if os.name != "posix" or output_dir.exists() or not torch.cuda.is_available():
        raise RuntimeError("AA inference requires WSL CUDA and new run_id")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    quality = json.loads(quality_path.read_text(encoding="utf-8"))
    if (selection.get("status") != "VALIDATION_SELECTED_CHECKPOINT_FROZEN"
            or selection.get("checkpoint_frozen") is not True
            or selection.get("lock_sha256") != sha(lock_path)
            or quality.get("status") != "READY_FOR_DECODER_SCORING"):
        raise RuntimeError("AA source lock/quality mismatch")
    chosen = selection["selection"]
    checkpoint = next(item for item in lock["checkpoints"]
                      if item["epoch"] == chosen["epoch"])
    checkpoint_path = linux_path(checkpoint["path"])
    if (sha(checkpoint_path) != chosen["checkpoint_sha256"]
            or sha(checkpoint_path) != checkpoint["sha256"]):
        raise RuntimeError("AA frozen checkpoint hash drift")
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if state["seed"] != 17 or state["epoch"] != chosen["epoch"]:
        raise RuntimeError("AA checkpoint provenance mismatch")
    model = SmallUNet().cuda().eval()
    model.load_state_dict(state["model"], strict=True)
    images = []
    for row in quality["rows"]:
        if row["route"] not in quality["selected_validation_routes"]:
            continue
        path = linux_path(row["capture_report_path"])
        if sha(path) != row["capture_report_sha256"]:
            raise RuntimeError("AA capture report hash drift")
        capture = json.loads(path.read_text(encoding="utf-8"))
        for frame in capture["rows"]:
            rgb_path = path.parent / f"{frame['sample_id']}_rgb.png"
            if sha(rgb_path) != frame["files"][rgb_path.name]:
                raise RuntimeError("AA RGB hash drift")
            bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
            if bgr is None or bgr.shape[:2] != (590, 1640):
                raise RuntimeError("AA RGB shape mismatch")
            images.append((row["route"], frame, rgb_path, bgr))
    if len(images) != 60:
        raise RuntimeError("AA validation coverage mismatch")
    with torch.no_grad():
        for _, _, _, bgr in images[:20]:
            model(_tensor(bgr))
        torch.cuda.synchronize()
    output_dir.mkdir(parents=True)
    rows = []
    for route, frame, rgb_path, bgr in images:
        t0 = time.perf_counter_ns()
        tensor = _tensor(bgr)
        with torch.no_grad():
            probability = torch.sigmoid(model(tensor))[0, 0].cpu().numpy()
        torch.cuda.synchronize()
        t1 = time.perf_counter_ns()
        path = output_dir / route / f"{frame['sample_id']}.npy"
        path.parent.mkdir(exist_ok=True)
        np.save(path, probability.astype(np.float16), allow_pickle=False)
        rows.append({"route": route, "sample_id": frame["sample_id"],
                     "frame_index": frame["frame_index"],
                     "timestamp_ns": frame["timestamp_ns"],
                     "rgb_sha256": sha(rgb_path), "probability_path": str(path),
                     "probability_sha256": sha(path),
                     "preprocess_and_model_ms": (t1-t0)/1e6})
    result = {"schema": "quan-aa2-frozen-probabilities-v1",
              "status": "PROBABILITY_COMPLETE",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "selection_sha256": sha(selection_path), "lock_sha256": sha(lock_path),
              "quality_sha256": sha(quality_path),
              "checkpoint_sha256": checkpoint["sha256"],
              "script_sha256": sha(Path(__file__)), "threshold": chosen["threshold"],
              "record_count": len(rows), "rows": rows,
              "predictor_inputs": ["RGB"],
              "predictor_excluded_inputs": ["map", "semantic", "pose", "depth", "legal labels"],
              "warning_enabled": False}
    (output_dir / "probability_manifest.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--quality", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = infer(args.selection, args.lock, args.quality, args.output_dir)
    print(json.dumps({"status": report["status"], "record_count": report["record_count"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
