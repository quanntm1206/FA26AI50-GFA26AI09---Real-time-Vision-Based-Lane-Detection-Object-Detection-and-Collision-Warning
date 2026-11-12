#!/usr/bin/env bash
# lane_test_once_protocol_v1: the one CULane TEST run for (a) CLRNet C2 RFS seeds 17/29/43 and (b) the lane student
# (deployed fp16 TFLite + ep30 of seeds 17/29/43). PREPARED ONLY: the user starts it. Refuses without --run and
#   LANE_TEST_ONCE_APPROVED=<sha256 of docs/reports/lane/lane_test_once_protocol_v1.json>
# Base CLRNet test numbers are reused from Task 2 (not re-run). A DONE marker blocks a second run.
#   LANE_TEST_ONCE_APPROVED=$(sha256sum docs/reports/lane/lane_test_once_protocol_v1.json | cut -c1-64) bash scripts/lane/test_once_lane.sh --run
set -eo pipefail
WT=$(cd "$(dirname "$0")/../.." && pwd)
PROTO=$WT/docs/reports/lane/lane_test_once_protocol_v1.json
OUT=/mnt/d/FA26AI71_lane_student/test_once
[[ "${1:-}" == "--run" ]] || { echo "refused: prepared only (lane_test_once_protocol_v1). Pass --run when the user starts it."; exit 3; }
[[ "${LANE_TEST_ONCE_APPROVED:-}" == "$(sha256sum "$PROTO" | cut -c1-64)" ]] || { echo "refused: LANE_TEST_ONCE_APPROVED != sha256($PROTO)"; exit 3; }
[[ -f $OUT/DONE ]] && { echo "refused: test already run ($OUT/DONE)"; exit 3; }
mkdir -p $OUT
P="/mnt/e/Đồ án/FA26AI71_Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance"
C="/mnt/e/Đồ án/data/canonical/CULane"; B=/mnt/d/FA26AI71_lane_student
LISTS=("full=$C/list/test.txt")
for f in "$C"/list/test_split/test*.txt; do n=$(basename "$f" .txt); LISTS+=("${n#test?_}=$f"); done
source ~/miniforge3/etc/profile.d/conda.sh && conda activate adas-lane-baselines
export PYTHONPATH="$P/src${PYTHONPATH:+:$PYTHONPATH}"
# (a) RFS, official CLRNet test path (same finalizer as the Task 2 base runs)
for s in 17 29 43; do
  id=clrnet_rfs_seed$s; A=/mnt/d/FA26AI71_lane_curve/artifacts
  sel=$A/experiments/$id/validation/checkpoint_selection.json
  ck=$(python -c "import json;print(json.load(open('$sel'))['checkpoint'])"); cfg=$(python -c "import json;print(json.load(open('$sel'))['config'])")
  [[ -f $A/experiments/$id/finalization/test_evaluation_report.json ]] || \
    python "$P/scripts/finalize_quan_lane_culane.py" --model clrnet --project-root "$P" --data-root "/mnt/e/Đồ án/data" \
      --artifact-root $A --run-id $id --checkpoint "$ck" --config "$cfg" --batch-size 8 --workers 2 | tail -3
done
# (b) student ep30 of every seed (PyTorch, same preprocess/decode as the app)
cd $WT
for s in 17 29 43; do
  R=$OUT/student_s${s}_ep30
  [[ -f $R/test_eval.json ]] && continue
  python scripts/lane/train_ufldv2_student.py --predict $B/stage2_l0.25_seed$s/ep30.pth --culane "$C" --list list/test.txt --pred-out $R/predictions --workers 4
  CULANE_ROOT="$C" python scripts/lane/eval_subset.py --pred $R/predictions --lists "${LISTS[@]}" --out $R/test_eval.json > /dev/null
done
conda deactivate
# (b') deployed fp16 TFLite (seed 43 ep20)
R=$OUT/student_deployed_fp16
if [[ ! -f $R/test_eval.json ]]; then
  ~/e5_export_venv/bin/python scripts/lane/student_tflite_val.py --tflite $B/export/ufldv2s800_student_tf/ufldv2s800_student_float16.tflite \
    --culane "$C" --out $R --list list/test.txt --allow-test-once "$PROTO"
  source ~/miniforge3/etc/profile.d/conda.sh && conda activate adas-lane-baselines
  CULANE_ROOT="$C" python scripts/lane/eval_subset.py --pred $R/predictions --lists "${LISTS[@]}" --out $R/test_eval.json > /dev/null
fi
python3 scripts/lane/test_once_summary.py --out $WT/docs/reports/lane/lane_test_once_v1.json
date -Is > $OUT/DONE
echo "TEST ONCE DONE"
