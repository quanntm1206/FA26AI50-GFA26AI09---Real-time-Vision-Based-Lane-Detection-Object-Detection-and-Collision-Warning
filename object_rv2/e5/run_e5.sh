#!/bin/bash
# E5 orchestrator (WSL Ubuntu-E). Every step is skip-if-done -> after a crash / power loss just run it again.
#   bash run_e5.sh            full Part D then Part L, then package
# Waits for the W2 training chain to finish first (the GPU and the 9.9 GB host RAM cannot hold both).
set -u
E5=/mnt/e/wt_e5/object_rv2/e5
P=~/adas_object_work/.venv/bin/python          # train / ONNX (ultralytics 8.4.171)
PX=~/e5_export_venv/bin/python                  # TFLite fp16 export + TFLite val (ultralytics 8.4.82)
L=/mnt/d/FA26AI71_d4/out/e5_run.log
cd $E5
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a $L; }
while pgrep -f run_w2_local.sh > /dev/null; do sleep 300; done
log "W2 chain not running -> E5 starts"
[ -x $PX ] || bash $E5/make_export_venv.sh 2>&1 | tail -n 5 | tee -a $L
$P e5.py preflight > /dev/null 2>&1; log "preflight written"
locked() { [ -f "$(cat /mnt/d/FA26AI71_d4/out/E5_CURRENT 2>/dev/null)/plan_locked.json" ]; }
locked || { $P e5.py bench_workers 2>&1 | grep -E "^[234] |CHOSEN|Error" | tee -a $L; $P e5.py lock 2>&1 | tail -n 1 | tee -a $L; }
locked || { log "STOP: lock failed (needs w2_decision.json with r5_verdict)"; exit 1; }
OUT=$(cat /mnt/d/FA26AI71_d4/out/E5_CURRENT)
cp -n /mnt/d/FA26AI71_d4/out/e5_preflight_latest.json $OUT/preflight.json
mkdir -p $OUT/scripts && cp -u $E5/*.py $E5/*.sh $OUT/scripts/
FREE=$(df --output=avail -BG /mnt/d | tail -1 | tr -dc 0-9)
if [ "$FREE" -lt 25 ]; then log "STOP: D: free ${FREE} GB < 25 GB"; exit 1; fi
if [ "$FREE" -lt 60 ] && ! grep -q disk_below_60GB $OUT/deviations.json 2>/dev/null; then
  $P -c "import sys; sys.path.insert(0,'$E5'); import e5; e5.deviation('preflight','disk_below_60GB','D: free ${FREE} GB < 60 GB required by the brief; estimated E5 need ~15 GB; user approved cleanup 2026-10-30 (caches -> Recycle Bin, carla_culane v1/v2 -> Drive)')"
fi
$P e5.py smoke 2>&1 | tee $OUT/smoke.log | grep -E "SMOKE OK|Error" | tee -a $L
[ -f $OUT/smoke/yolo26n/ok ] && [ -f $OUT/smoke/yolo11n/ok ] || { log "STOP: detector smoke failed (smoke.log)"; exit 1; }
[ -f $OUT/smoke/tflite_ok ] || { mkdir -p $OUT/smoke/tfl && cp $OUT/smoke/yolo11n/train/weights/last.pt $OUT/smoke/tfl/ && \
  (cd /tmp && $PX -c "from ultralytics import YOLO; YOLO('$OUT/smoke/tfl/last.pt').export(format='tflite', half=True, imgsz=[544,960])") \
  > $OUT/smoke/tflite.log 2>&1 && ls $OUT/smoke/tfl/*/*float16.tflite > /dev/null 2>&1 && touch $OUT/smoke/tflite_ok; }
[ -f $OUT/smoke/tflite_ok ] || log "WARNING: TFLite fp16 smoke export failed (smoke/tflite.log); runs continue, failure logged per run"
[ -f $OUT/L-a/val_metrics.json ] || bash $E5/run_lane.sh smoke 2>&1 | tail -n 2 | tee -a $L
$P e5.py sanity 2>&1 | grep -E "sanity|failed" | tee -a $L || exit 1
grep -q '"pass": true' $OUT/d1_sanity.json || { log "STOP: D1 sanity failed"; exit 1; }
for R in D-a D-b D-c D-d; do
  if [ $R = D-d ]; then
    $P e5.py overlap 2>&1 | tail -n 2 | tee -a $L
    grep -q '"verdict": "no_overlap"' $OUT/D-d/overlap_check.json || { log "D-d skipped: overlap not ruled out"; continue; }
  fi
  log "=== $R train"
  $P e5.py train $R 2>&1 | tee -a $OUT/${R}_train.log | grep -E "^ *[0-9]+/30 .*100%|done already|DEVIATION|Error" | tail -n 3
  [ -f $OUT/$R/train.done ] || { log "STOP: $R training did not finish (see ${R}_train.log); re-run run_e5.sh"; exit 1; }
  $P e5.py val $R 2>&1 | tail -n 1 | tee -a $L
  $P e5.py info $R 2>&1 | tail -n 1 | tee -a $L
  $P e5.py onnx $R 2>&1 | grep -E "DEVIATION|Error" | tee -a $L
  $PX e5.py tflite $R 2>&1 | tee -a $OUT/${R}_tflite_export.log | grep -E "DEVIATION|Error" | tee -a $L
  $PX e5.py val_tflite $R 2>&1 | grep -E "tflite mAP50|DEVIATION" | tee -a $L
done
bash $E5/run_lane.sh 2>&1 | tee -a $L
$P e5.py package 2>&1 | tail -n 1 | tee -a $L
log "E5 FINISHED"
