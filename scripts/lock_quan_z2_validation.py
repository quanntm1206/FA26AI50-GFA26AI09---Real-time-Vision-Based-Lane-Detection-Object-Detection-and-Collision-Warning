"""Pre-register validation-only checkpoint/threshold selection after Z2 training."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from scripts.validate_quan_carla_roadline_dynamic import sha


def local_path(value: str) -> Path:
    if value.startswith("/mnt/") and len(value) > 7 and value[6] == "/":
        return Path(value[5].upper() + ":/" + value[7:])
    return Path(value)


def lock(protocol_path: Path, dataset_path: Path, training_path: Path,
         y_lock_path: Path, oracle_path: Path, output_path: Path) -> dict:
    if output_path.exists():
        raise RuntimeError("Z2 validation lock already exists")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    training = json.loads(training_path.read_text(encoding="utf-8"))
    oracle = json.loads(oracle_path.read_text(encoding="utf-8"))
    if (protocol.get("schema") != "quan-z1b-rgb-roadline-pilot-protocol-v1"
            or dataset.get("status") != "FROZEN_FOR_TRAINING"
            or training.get("status") != "TRAINING_COMPLETE_SELECTION_PENDING"
            or training.get("epochs_completed") != 20
            or training.get("protocol_sha256") != sha(protocol_path)
            or training.get("dataset_sha256") != sha(dataset_path)
            or oracle.get("status") != "VALIDATION_ORACLE_DIAGNOSTIC_ONLY"
            or oracle.get("dataset_sha256") != sha(dataset_path)
            or oracle.get("decoder_sha256") != sha(Path(__file__).with_name(
                "quan_z_roadline_decoder_v2.py"))):
        raise RuntimeError("Z2 validation prerequisite mismatch")
    y_lock = json.loads(y_lock_path.read_text(encoding="utf-8"))
    q0_item = y_lock["files"]["q0"]
    if sha(Path(q0_item["path"])) != q0_item["sha256"]:
        raise RuntimeError("Z2 Q0 hash mismatch")
    checkpoints = []
    for row in training["metrics"]:
        path = local_path(row["checkpoint_path"])
        if sha(path) != row["checkpoint_sha256"]:
            raise RuntimeError("Z2 checkpoint hash mismatch")
        checkpoints.append({"epoch": row["epoch"], "path": str(path),
                            "sha256": row["checkpoint_sha256"]})
    output = {"schema": "quan-z2-validation-selection-lock-v1",
              "status": "LOCKED_BEFORE_CHECKPOINT_SCORING",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "sources": {"protocol": {"path": str(protocol_path), "sha256": sha(protocol_path)},
                          "dataset": {"path": str(dataset_path), "sha256": sha(dataset_path)},
                          "training": {"path": str(training_path), "sha256": sha(training_path)},
                          "y_lock": {"path": str(y_lock_path), "sha256": sha(y_lock_path)},
                          "oracle": {"path": str(oracle_path), "sha256": sha(oracle_path)},
                          "decoder": {"path": str(Path(__file__).with_name(
                              "quan_z_roadline_decoder_v2.py")),
                                      "sha256": sha(Path(__file__).with_name(
                                          "quan_z_roadline_decoder_v2.py"))}},
              "checkpoints": checkpoints,
              "thresholds": [0.3, 0.5, 0.7],
              "primary_method": "all_decoded",
              "selection_rule": (
                  "maximize minimum two-side frames over four validation episodes; "
                  "then maximize total two-side frames; then minimize unknown candidates; "
                  "then minimize shifted matches; then earliest epoch and lower threshold; "
                  "no development/test selection"),
              "candidate_count": 60,
              "validation_episode_count": 4,
              "validation_frames": 120,
              "predictor_inputs": ["RGB"],
              "evaluator_only_inputs": ["CARLA map-conditioned side masks"],
              "warning_enabled": False}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as stream:
        json.dump(output, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "dataset", "training", "y-lock", "oracle", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = lock(args.protocol, args.dataset, args.training,
                  args.y_lock, args.oracle, args.output)
    print(json.dumps({"status": result["status"],
                      "candidate_count": result["candidate_count"],
                      "sha256": sha(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
