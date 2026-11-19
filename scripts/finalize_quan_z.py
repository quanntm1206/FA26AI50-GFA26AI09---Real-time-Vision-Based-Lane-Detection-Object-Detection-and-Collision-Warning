"""Freeze Z0–Z4 simulator pilot decision without promoting development diagnostics."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re

from scripts.validate_quan_carla_roadline_dynamic import sha


def finalize(paths: dict[str, Path], output_path: Path) -> dict:
    if output_path.exists():
        raise RuntimeError("Z decision exists; use new run_id")
    sources = {name: {"path": str(path), "sha256": sha(path)}
               for name, path in paths.items()}
    protocol = json.loads(paths["protocol"].read_text(encoding="utf-8"))
    quality = json.loads(paths["quality"].read_text(encoding="utf-8"))
    training = json.loads(paths["training"].read_text(encoding="utf-8"))
    selection = json.loads(paths["selection"].read_text(encoding="utf-8"))
    inference = json.loads(paths["inference"].read_text(encoding="utf-8"))
    score = json.loads(paths["score"].read_text(encoding="utf-8"))
    forensic = json.loads(paths["failure_stage"].read_text(encoding="utf-8"))
    gallery = json.loads(paths["gallery"].read_text(encoding="utf-8"))
    y = json.loads(paths["y_decision"].read_text(encoding="utf-8"))
    test_text = paths["tests"].read_text(encoding="utf-8", errors="replace")
    match = re.search(r"(\d+) passed, (\d+) skipped in", test_text)
    if (protocol.get("schema") != "quan-z1b-rgb-roadline-pilot-protocol-v1"
            or quality.get("status") != "READY_BINARY_ROADLINE_TRAINING"
            or quality.get("training_allowed") is not True
            or quality.get("image_bytes") > protocol["budget"]["max_all_new_capture_bytes"]
            or training.get("status") != "TRAINING_COMPLETE_SELECTION_PENDING"
            or training.get("epochs_completed") != 20
            or selection.get("status") != "VALIDATION_SELECTED_CHECKPOINT_FROZEN"
            or selection.get("checkpoint_frozen") is not True
            or inference.get("status") != "PREDICTION_COMPLETE"
            or inference.get("record_count") != 60
            or score.get("status") != "NO_GO_DEVELOPMENT"
            or score.get("confirmation_allowed") is not False
            or score.get("record_count") != 60
            or forensic.get("status") != "DEVELOPMENT_FORENSIC_ONLY"
            or forensic.get("record_count") != 60
            or gallery.get("record_count") != 60
            or y.get("status") != "NO_GO_DEVELOPMENT"
            or match is None or int(match.group(1)) < 900):
        raise RuntimeError("Z final evidence incomplete")
    gate = protocol["development_gate"]
    metrics = score["summaries"]
    if (metrics["Town04_road5"]["two_side_frames"] >= gate["min_two_side_frames_each"]
            or metrics["Town05_road19"]["two_side_frames"] < gate[
                "min_two_side_frames_each"]):
        raise RuntimeError("Z NO-GO rationale changed")
    if forensic["summaries"]["Town04_road5"]["left"].get(
            "DECODER_OR_GEOMETRY_MISS") != 27:
        raise RuntimeError("Z failure-stage evidence drift")
    decision = {"schema": "quan-z4-segmentation-pilot-decision-v1",
                "status": "NO_GO_DEVELOPMENT",
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "claim_scope": "CARLA development diagnostic; no real-road/physical/legal accuracy",
                "training_data": {"episodes": quality["episode_count"],
                                  "frames": quality["frame_count"],
                                  "all_new_capture_bytes_including_excluded":
                                      quality["image_bytes"],
                                  "excluded_after_label_quality": [
                                      "Town05 road5", "Town05 road24"]},
                "model": {"architecture": "small RGB-only U-Net",
                          "seed": 17, "epochs": 20,
                          "selected_epoch": selection["selection"]["epoch"],
                          "selected_threshold": selection["selection"]["threshold"],
                          "checkpoint_sha256": selection["selection"]["checkpoint_sha256"],
                          "validation_min_two_side_frames":
                              selection["selection"]["min_two_side_frames"],
                          "development": metrics,
                          "runtime": inference["runtime"]},
                "frozen_y_comparator_two_side_frames": {
                    source: {model: y["models"][model]["two_side_frames"][source]
                             for model in y["models"]}
                    for source in metrics},
                "failure_stage": forensic["summaries"],
                "reason_codes": ["TOWN04_CURVED_DASHED_LEFT_PROPOSAL_RECONSTRUCTION_FAIL",
                                 "DEVELOPMENT_GATE_BELOW_25_OF_30"],
                "confirmation": "SKIPPED_PRE_REGISTERED_DEVELOPMENT_GATE_NOT_MET",
                "new_confirmation_captures": 0,
                "sources": sources,
                "full_python_tests": {"passed": int(match.group(1)),
                                      "skipped": int(match.group(2))},
                "warning_enabled": False,
                "external_gates_pending": ["A73 physical calibration",
                                           "human-adjudicated legal labels"]}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as stream:
        json.dump(decision, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return decision


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "quality", "training", "selection", "inference",
                 "score", "failure-stage", "gallery", "y-decision", "tests", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    paths = {"protocol": args.protocol, "quality": args.quality,
             "training": args.training, "selection": args.selection,
             "inference": args.inference, "score": args.score,
             "failure_stage": args.failure_stage, "gallery": args.gallery,
             "y_decision": args.y_decision, "tests": args.tests}
    result = finalize(paths, args.output)
    print(json.dumps({"status": result["status"],
                      "development": result["model"]["development"],
                      "confirmation": result["confirmation"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
