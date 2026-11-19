#!/bin/bash
# Lane Task 2 pipeline (display-only window). Runs in order:
#  1) wait for CULane TEST of LaneATT s29/s43 + CLRNet s17/29/43 (lane_test_seeds.sh, already running)
#  2) wait for UFLD seed 29 training (already running, nohup)
#  3) train UFLD seed 43 (50 epochs, same cfg)
#  4) freeze on val + CULane TEST for UFLD seed 29 and 43
#  5) fill the seed tables in the lane report + rebuild docx
#  6) write DONE marker (Claude then runs /professor-check)
set -u
P="/mnt/e/Đồ án/FA26AI71_Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance"
Q=/mnt/e/FA26AI71_Quan/artifacts/experiments
D=/mnt/d/FA26AI71_lane_seeds
PY=~/miniforge3/envs/adas-lane-baselines/bin/python
WINPY=/mnt/c/Users/Admin/AppData/Local/Programs/Python/Python312/python.exe
LOG=/mnt/e/FA26AI71_Quan/artifacts/lane/lane_pipeline_20261024.log
DONE=/mnt/e/FA26AI71_Quan/artifacts/lane/lane_pipeline_DONE
UCFG="$P/external/lane/ufld/configs/culane.py"
export PYTHONPATH=/mnt/e/FA26AI71_Quan/lane_worktree/src
rm_done() { [ -f $DONE ] && mv $DONE $DONE.old; }
say() { echo "[$(date '+%d/%m %H:%M')] $*" | tee -a $LOG; }
bar() { echo; echo "================ $* ================" | tee -a $LOG; }
epoch_of() { ls $1/output/*/ep*.pth 2>/dev/null | sed 's/.*ep0*\([0-9]*\)\.pth/\1/' | sort -n | tail -1; }
rm_done

bar "1/5  CULane TEST: LaneATT s29/s43 + CLRNet s17/29/43"
for R in laneatt_confirm_seed29 laneatt_confirm_seed43 clrnet_confirm_seed17 clrnet_confirm_seed29 clrnet_confirm_seed43; do
  while [ ! -f $Q/$R/finalization/test_evaluation_report.json ]; do
    n=$(find $Q/$R/finalization/test -name '*.lines.txt' 2>/dev/null | wc -l)
    printf "\r  %-26s đang chấm: %6d / 34680 ảnh   " $R $n; sleep 60
  done
  F=$($PY -c "import json;d=json.load(open('$Q/$R/finalization/test_evaluation_report.json'))['official_culane'];print(round(100*(d.get('aggregate',d)['f_measure']),2))")
  echo; say "  $R  TEST F1 = $F"
done

bar "2/5  UFLD seed 29 train (50 epoch)"
W=$(cat $D/ufld_seed29/pid)
while kill -0 $W 2>/dev/null; do
  e=$(epoch_of $D/ufld_seed29); p=$(tail -c 400 $D/ufld_seed29/train.log | tr '\r' '\n' | grep -o '[0-9]*%|' | tail -1)
  printf "\r  seed 29: epoch %s/50 (xong), epoch hiện tại %s   " "${e:-?}" "${p:-?}"; sleep 60
done
echo; say "  UFLD seed 29 xong: $(ls $D/ufld_seed29/output/*/ep*.pth)"

bar "3/5  UFLD seed 43 train (50 epoch)"
O=$D/ufld_seed43; mkdir -p $O/output
if [ -z "$(ls $O/output/*/ep049.pth 2>/dev/null)" ]; then
  cd "$P/external/lane/ufld"
  $PY /mnt/e/FA26AI71_Quan/lane_worktree/scripts/run_seeded_python.py --seed 43 --script "$P/external/lane/ufld/train.py" -- "$UCFG" \
    --data_root "/mnt/e/Đồ án/data/canonical/CULane" --log_path $O/output --note _ufld_seed43 > $O/train.log 2>&1 &
  T=$!; echo $T > $O/pid
  python3 ~/khang_proto_v1/ufld_prune.py $O/output $T 2 > $O/prune.log 2>&1 &
  while kill -0 $T 2>/dev/null; do
    e=$(epoch_of $O); p=$(tail -c 400 $O/train.log | tr '\r' '\n' | grep -o '[0-9]*%|' | tail -1)
    printf "\r  seed 43: epoch %s/50 (xong), epoch hiện tại %s   " "${e:-?}" "${p:-?}"; sleep 60
  done
  echo
fi
say "  UFLD seed 43 xong: $(ls $O/output/*/ep*.pth)"

bar "4/5  UFLD seed 29/43: chốt checkpoint trên val + chấm CULane TEST"
cd /mnt/e/FA26AI71_Quan/lane_worktree
for S in 29 43; do
  R=ufld_confirm_seed$S; CK=$(ls $D/ufld_seed$S/output/*/ep049.pth | head -1)
  if [ ! -f $Q/$R/validation/checkpoint_selection.json ]; then
    say "  $R: val inference + freeze ($CK)"
    $PY scripts/freeze_quan_lane_checkpoint.py --model ufld --project-root "$P" --data-root "/mnt/e/Đồ án/data" \
      --artifact-root /mnt/e/FA26AI71_Quan/artifacts --run-id $R --checkpoint "$CK" --config "$UCFG" --seed $S \
      --batch-size 8 --workers 4 2>&1 | grep -v -i warn | tail -3 | tee -a $LOG
  fi
  if [ ! -f $Q/$R/finalization/test_evaluation_report.json ]; then
    say "  $R: CULane TEST"
    $PY scripts/finalize_quan_lane_culane.py --model ufld --project-root "$P" --data-root "/mnt/e/Đồ án/data" \
      --artifact-root /mnt/e/FA26AI71_Quan/artifacts --run-id $R --checkpoint "$CK" --config "$UCFG" \
      --batch-size 8 --workers 4 2>&1 | grep -v -i warn | tail -3 | tee -a $LOG
  fi
  F=$($PY -c "import json;d=json.load(open('$Q/$R/finalization/test_evaluation_report.json'))['official_culane'];print(round(100*(d.get('aggregate',d)['f_measure']),2))")
  say "  $R  TEST F1 = $F"
done

bar "5/5  Điền số vào báo cáo + build docx"
$WINPY -X utf8 'C:\Users\Admin\Desktop\Báo cáo Task 2\lane_charts\fill_lane_seeds.py' 2>&1 | tee -a $LOG

date '+%d/%m %H:%M' > $DONE
bar "XONG. Báo Claude chạy /professor-check (Claude tự nhận tín hiệu từ file DONE)."
