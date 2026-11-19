"""Export frozen AC RGB-only side probabilities for AD decoder development."""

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
from scripts.quan_ac_instance_model import SmallUNetSide
from scripts.validate_quan_carla_roadline_dynamic import sha


def _tensor(bgr: np.ndarray) -> torch.Tensor:
    rgb = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (800, 288),
                     interpolation=cv2.INTER_AREA)
    array = np.ascontiguousarray(rgb.transpose(2, 0, 1)).astype(np.float32)/255
    return torch.from_numpy(array[None]).cuda()


def infer(decision_path: Path, quality_path: Path, output_dir: Path) -> dict:
    if os.name != "posix" or output_dir.exists() or not torch.cuda.is_available():
        raise RuntimeError("AD inference requires WSL CUDA and a new run_id")
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    quality = json.loads(quality_path.read_text(encoding="utf-8"))
    if (decision.get("schema") != "quan-ac3-instance-aware-decision-v1"
            or decision.get("status") != "NO_GO_DEVELOPMENT"
            or decision.get("confirmation_allowed") is not False
            or quality.get("status") != "READY_FOR_DECODER_SCORING"):
        raise RuntimeError("AD frozen source status mismatch")
    checkpoint_item = decision["selected_checkpoint"]
    checkpoint_path = linux_path(checkpoint_item["path"])
    if (checkpoint_item["epoch"] != 5 or checkpoint_item["threshold"] != 0.5
            or sha(checkpoint_path) != checkpoint_item["sha256"]):
        raise RuntimeError("AD selected checkpoint drift")
    source = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if source.get("epoch") != 5 or source.get("seed") != 17:
        raise RuntimeError("AD checkpoint metadata mismatch")
    model = SmallUNetSide().cuda().eval()
    model.load_state_dict(source["model"], strict=True)
    images = []
    for row in quality["rows"]:
        if row["route"] not in quality["selected_validation_routes"]:
            continue
        capture_path = linux_path(row["capture_report_path"])
        if sha(capture_path) != row["capture_report_sha256"]:
            raise RuntimeError("AD capture report drift")
        capture = json.loads(capture_path.read_text(encoding="utf-8"))
        if capture.get("frame_count") != 30 or capture.get("warning_enabled") is not False:
            raise RuntimeError("AD capture status mismatch")
        for frame in capture["rows"]:
            rgb_path = capture_path.parent / f"{frame['sample_id']}_rgb.png"
            if sha(rgb_path) != frame["files"].get(rgb_path.name):
                raise RuntimeError("AD RGB hash drift")
            bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
            if bgr is None or bgr.shape[:2] != (590, 1640):
                raise RuntimeError("AD RGB decode mismatch")
            images.append((row["route"], frame, rgb_path, bgr))
    if len(images) != 60:
        raise RuntimeError("AD RGB coverage mismatch")
    with torch.no_grad():
        for _, _, _, bgr in images[:20]:
            model(_tensor(bgr))
        torch.cuda.synchronize()
    output_dir.mkdir(parents=True)
    rows = []
    for route, frame, rgb_path, bgr in images:
        start = time.perf_counter_ns()
        tensor = _tensor(bgr)
        after_preprocess = time.perf_counter_ns()
        with torch.no_grad():
            probabilities = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()
        torch.cuda.synchronize()
        after_model = time.perf_counter_ns()
        if (probabilities.shape != (3, 288, 800)
                or not np.isfinite(probabilities).all()
                or not np.allclose(probabilities.sum(axis=0), 1, atol=1e-5)):
            raise RuntimeError("AD probability contract mismatch")
        path = output_dir / route / f"{frame['sample_id']}.npy"
        path.parent.mkdir(exist_ok=True)
        np.save(path, probabilities.astype(np.float16), allow_pickle=False)
        rows.append({"route": route, "sample_id": frame["sample_id"],
                     "frame_index": frame["frame_index"],
                     "timestamp_ns": frame["timestamp_ns"],
                     "rgb_sha256": sha(rgb_path),
                     "probability_path": str(path), "probability_sha256": sha(path),
                     "preprocess_ms": (after_preprocess-start)/1e6,
                     "model_ms": (after_model-after_preprocess)/1e6})
    report = {"schema": "quan-ad0-frozen-side-probabilities-v1",
              "status": "PROBABILITY_COMPLETE",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "ac_decision_sha256": sha(decision_path),
              "aa_quality_sha256": sha(quality_path),
              "checkpoint_sha256": checkpoint_item["sha256"],
              "script_sha256": sha(Path(__file__)),
              "record_count": len(rows), "rows": rows,
              "runtime_protocol": "batch 1, 20 warm-up, preloaded RGB, disk I/O not timed",
              "predictor_inputs": ["RGB"],
              "predictor_excluded_inputs": ["map", "pose", "semantic", "depth",
                                            "evaluator masks", "legal labels"],
              "warning_enabled": False}
    (output_dir / "probability_manifest.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ac-decision", type=Path, required=True)
    parser.add_argument("--aa-quality", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = infer(args.ac_decision, args.aa_quality, args.output_dir)
    print(json.dumps({"status": result["status"], "record_count": result["record_count"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
