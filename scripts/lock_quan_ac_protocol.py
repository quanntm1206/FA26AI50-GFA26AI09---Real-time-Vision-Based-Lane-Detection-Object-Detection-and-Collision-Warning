"""Pre-register AC RGB instance-aware pilot before training."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

from scripts.validate_quan_carla_roadline_dynamic import sha


def lock(ac_dataset: Path, ab_decision: Path, z_selection: Path,
         z_lock: Path, aa_reference: Path, aa_quality: Path,
         model_script: Path, train_script: Path, output: Path) -> dict:
    if output.exists():
        raise RuntimeError("AC protocol exists")
    dataset = json.loads(ac_dataset.read_text(encoding="utf-8"))
    decision = json.loads(ab_decision.read_text(encoding="utf-8"))
    selection = json.loads(z_selection.read_text(encoding="utf-8"))
    z = json.loads(z_lock.read_text(encoding="utf-8"))
    refs = json.loads(aa_reference.read_text(encoding="utf-8"))
    if (dataset.get("status") != "TRAIN_LABELS_READY"
            or dataset.get("train_frames") != 240
            or decision.get("status") != "NO_GO_COMPONENT_TRACE"
            or selection.get("checkpoint_frozen") is not True
            or selection.get("lock_sha256") != sha(z_lock)
            or refs.get("record_count") != 60
            or dataset.get("aa_quality_sha256") != sha(aa_quality)):
        raise RuntimeError("AC source status mismatch")
    chosen = selection["selection"]
    checkpoint = next(item for item in z["checkpoints"]
                      if item["epoch"] == chosen["epoch"])
    if checkpoint["sha256"] != chosen["checkpoint_sha256"]:
        raise RuntimeError("AC Z checkpoint mismatch")
    git_revision = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                           text=True).strip()
    sources = {name: {"path": str(path.resolve()), "sha256": sha(path)}
               for name, path in (("ac_dataset", ac_dataset),
                                  ("ab_decision", ab_decision),
                                  ("z_selection", z_selection),
                                  ("z_lock", z_lock),
                                  ("aa_reference", aa_reference),
                                  ("aa_quality", aa_quality),
                                  ("model_script", model_script),
                                  ("train_script", train_script))}
    report = {"schema": "quan-ac0-instance-aware-pilot-protocol-v1",
              "status": "LOCKED_BEFORE_TRAINING",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "git_revision": git_revision, "worktree_dirty": True,
              "sources": sources,
              "warm_start": {"checkpoint_path": checkpoint["path"],
                             "checkpoint_sha256": checkpoint["sha256"],
                             "epoch": chosen["epoch"],
                             "load": "strict shared encoder/decoder only; new 3-class output head"},
              "training": {"seed": 17, "max_epochs": 12, "batch_size": 8,
                           "input_wh": [800, 288], "optimizer": "AdamW",
                           "learning_rate": 0.0001, "weight_decay": 0.0001,
                           "loss": "cross_entropy weights [1,12,12], ignore_index 255",
                           "augmentation": "horizontal flip p=.5 with left-right label swap; brightness .85..1.15",
                           "train_frames": 240, "validation_for_selection": "AA 60 frames, route-level development",
                           "max_gpu_seconds": 1800,
                           "checkpoint_selection": "maximize minimum two-side frames across AA routes; then total two-side; then fewest unknown; no test"},
              "decoder": {"method": "side probability row trace", "threshold_grid": [0.5, 0.7],
                          "min_support_rows": 8, "no_extrapolation": True},
              "gate_before_unseen_confirmation": {
                  "min_two_side_frames_each_aa_route": 25,
                  "reference_ready_frames_each": 30,
                  "unknown_candidates_not_worse_than_frozen_v2_each": True,
                  "shifted_match_total_max": 0,
                  "p95_total_latency_ms_max": 33.3},
              "predictor_inputs": ["RGB"],
              "predictor_excluded_inputs": ["map", "pose", "semantic", "depth",
                                            "evaluator masks", "legal labels"],
              "warning_enabled": False,
              "claim_scope": "CARLA development RGB ego-side instance pilot"}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ac-dataset", "ab-decision", "z-selection", "z-lock",
                 "aa-reference", "aa-quality", "model-script", "train-script",
                 "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = lock(args.ac_dataset, args.ab_decision, args.z_selection,
                  args.z_lock, args.aa_reference, args.aa_quality,
                  args.model_script, args.train_script, args.output)
    print(json.dumps({"status": result["status"], "sha256": sha(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
