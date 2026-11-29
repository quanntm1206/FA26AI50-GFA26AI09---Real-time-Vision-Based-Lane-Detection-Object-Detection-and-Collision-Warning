#!/bin/bash
# R5 replaces the R2 slot (addendum 2026-10-31). The running chain has a fixed JOBS list: wait for the last R3 result, stop
# the chain before R2 trains, then run the 6 R5 jobs. A partial R2 folder is left in place. Check every 2 min.
D=/mnt/d/FA26AI71_d4
LAST=$D/runs_w2/w2_r3_foldB_s43/result.json
LOG=$D/w4/switch_r2_to_r5.log
echo "waiting for $LAST $(date -u)" >> $LOG
while [ ! -f "$LAST" ]; do
  sleep 120
  pgrep -f run_w2_local.sh >/dev/null || { echo "chain ended before the last R3 result $(date -u); not switching" >> $LOG; exit 1; }
done
pkill -f run_w2_local.sh
sleep 2
pkill -f "train_d4.py --job w2_r2_"
sleep 5
if pgrep -f train_d4.py >/dev/null; then echo "a trainer is still running; not starting R5 $(date -u)" >> $LOG; exit 1; fi
echo "switched to R5 $(date -u)" >> $LOG
JOBS="w2_r5_foldA_s17 w2_r5_foldA_s29 w2_r5_foldA_s43 w2_r5_foldB_s17 w2_r5_foldB_s29 w2_r5_foldB_s43" WORKERS=2 \
  bash /mnt/e/wt_d4/docs/reports/review2/repro/d4_scripts/run_w2_local.sh 2>&1 | tee -a $D/runs_w2_train.log
