"""Fail-closed AC pilot handoff: selected checkpoint is development-only."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re

from scripts.lock_quan_z2_validation import local_path
from scripts.validate_quan_carla_roadline_dynamic import sha


def finalize(protocol_path: Path, training_path: Path, selection_path: Path,
             gallery_path: Path, test_log_path: Path, output_path: Path) -> dict:
    if output_path.exists():
        raise RuntimeError("AC final decision exists")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    training = json.loads(training_path.read_text(encoding="utf-8"))
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    gallery = json.loads(gallery_path.read_text(encoding="utf-8"))
    test_log = test_log_path.read_text(encoding="utf-8")
    match = re.search(r"(\d+) passed, (\d+) skipped", test_log)
    if (protocol.get("status") != "LOCKED_BEFORE_TRAINING"
            or training.get("status") != "TRAINING_COMPLETE_SELECTION_PENDING"
            or training.get("epochs_completed") != 12
            or training.get("protocol_sha256") != sha(protocol_path)
            or selection.get("status") != "NO_GO_DEVELOPMENT"
            or selection.get("confirmation_allowed") is not False
            or selection.get("protocol_sha256") != sha(protocol_path)
            or selection.get("training_report_sha256") != sha(training_path)
            or selection.get("record_count") != 1440
            or selection.get("selection_checkpoint_frozen") is not True
            or gallery.get("selection_sha256") != sha(selection_path)
            or gallery.get("status") != "READY"
            or not match or int(match.group(1)) < 925):
        raise RuntimeError("AC completion evidence mismatch")
    chosen = selection["selection"]
    if len(chosen) != 2 or len({r["epoch"] for r in chosen}) != 1 or len({r["threshold"] for r in chosen}) != 1:
        raise RuntimeError("AC selected config mismatch")
    checkpoint = next(item for item in training["metrics"]
                      if item["epoch"] == chosen[0]["epoch"])
    checkpoint_path = local_path(checkpoint["checkpoint_path"])
    if (sha(checkpoint_path) != checkpoint["checkpoint_sha256"]
            or checkpoint["checkpoint_sha256"] != chosen[0]["checkpoint_sha256"]):
        raise RuntimeError("AC selected checkpoint drift")
    result = {"schema": "quan-ac3-instance-aware-decision-v1",
              "status": "NO_GO_DEVELOPMENT",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "protocol": {"path": str(protocol_path), "sha256": sha(protocol_path)},
              "training": {"path": str(training_path), "sha256": sha(training_path),
                           "epochs_completed": 12, "seed": 17},
              "selected_checkpoint": {"path": str(checkpoint_path),
                                      "sha256": checkpoint["checkpoint_sha256"],
                                      "epoch": checkpoint["epoch"],
                                      "threshold": chosen[0]["threshold"],
                                      "frozen_for_diagnostic_only": True},
              "validation_selection": {"path": str(selection_path),
                                       "sha256": sha(selection_path),
                                       "summaries": chosen,
                                       "raw_records_path": selection["raw_records_path"],
                                       "raw_records_sha256": selection["raw_records_sha256"]},
              "gallery": {"path": str(gallery_path), "sha256": sha(gallery_path),
                          "sample_count": gallery["sample_count"]},
              "tests": {"path": str(test_log_path), "sha256": sha(test_log_path),
                        "passed": int(match.group(1)), "skipped": int(match.group(2)),
                        "exit_code": 0},
              "confirmation_allowed": False,
              "confirmation_captured": False,
              "claim_scope": "CARLA AA development reused for AC checkpoint selection; no unseen/road-real/physical/legal claim",
              "warning_enabled": False}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "training", "selection", "gallery",
                 "test-log", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = finalize(args.protocol, args.training, args.selection,
                      args.gallery, args.test_log, args.output)
    print(json.dumps({"status": result["status"], "checkpoint": result["selected_checkpoint"],
                      "confirmation_allowed": result["confirmation_allowed"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
