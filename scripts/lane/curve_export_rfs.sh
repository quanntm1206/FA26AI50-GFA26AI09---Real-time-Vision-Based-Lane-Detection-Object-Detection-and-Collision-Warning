#!/usr/bin/env bash
# lane_curve_protocol_v1: export the C2 RFS variant (passed V1/V2) to ONNX for the phone.
# Candidate = highest frozen VAL F1 among the 3 RFS seeds (checkpoint_selection.json, validation only, test never used),
# exported with the same script + contract as the deployed CLRNet (export_quan_lane_onnx.py, 800x320, opset 18).
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate adas-lane-baselines
P="/mnt/e/Đồ án/FA26AI71_Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance"
A=/mnt/d/FA26AI71_lane_curve/artifacts; OUT=/mnt/d/FA26AI71_lane_curve/export
mkdir -p $OUT
python - $A $OUT/rfs_comparison.json <<'PY'
import json, sys
from pathlib import Path
A, out = Path(sys.argv[1]), Path(sys.argv[2])
rows = []
for s in (17, 29, 43):
    f = json.load(open(A / f"experiments/clrnet_rfs_seed{s}/validation/checkpoint_selection.json"))
    assert f["status"] == "FROZEN" and f["selection_split"] == "validation" and f["test_used_for_selection"] is False
    v = f["validation"]
    rows.append({"model_id": "clrnet-r18", "run_id": f["run_id"], "seed": s, "split": "validation",
                 "selection_split": "validation", "test_used_for_selection": False,
                 "evidence_pass": v["prediction_files"] == v["expected_predictions"],
                 "f1": v["official_culane"]["f_measure"], "checkpoint": f["checkpoint"],
                 "checkpoint_sha256": f["checkpoint_sha256"], "config": f["config"], "config_sha256": f["config_sha256"],
                 "raw_evaluator_output": v["raw_evaluator_output"]})
json.dump({"schema": "lane-curve-rfs-export-candidates-v1", "selection_split": "validation",
           "test_used_for_selection": False, "confirmation_runs": rows}, open(out, "w"), indent=1)
print("candidates", [(r["seed"], r["f1"]) for r in rows])
PY
python "$P/scripts/export_quan_lane_onnx.py" --model clrnet --project-root "$P" --data-root "/mnt/e/Đồ án/data" \
  --comparison-json $OUT/rfs_comparison.json --output-root $OUT/clrnet_rfs_bestval 2>&1 | tail -4
