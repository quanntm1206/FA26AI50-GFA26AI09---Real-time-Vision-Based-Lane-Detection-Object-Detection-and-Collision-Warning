#!/bin/bash
# E5 Part L ahead of Part D (plan Part U3): start after `eval_w2.sh predict`, while the W2 review leaves the GPU idle.
# run_e5.sh later reuses the same output dir and skips what is done here.
set -u
E5=/mnt/e/wt_e5/object_rv2/e5
P=~/adas_object_work/.venv/bin/python
L=/mnt/d/FA26AI71_d4/out/e5_run.log
cd $E5
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a $L; }
if pgrep -f "run_w2_local.sh|d4_eval.py predict" > /dev/null; then log "STOP: W2 training or predict still running"; exit 1; fi
FREE=$(df --output=avail -BG /mnt/d | tail -1 | tr -dc 0-9)
if [ "$FREE" -lt 25 ]; then log "STOP: D: free ${FREE} GB < 25 GB"; exit 1; fi
[ -f /mnt/d/FA26AI71_d4/out/E5_CURRENT ] || $P e5.py lock_lane 2>&1 | tail -n 1 | tee -a $L
[ -f /mnt/d/FA26AI71_d4/out/E5_CURRENT ] || { log "STOP: lock_lane failed"; exit 1; }
OUT=$(cat /mnt/d/FA26AI71_d4/out/E5_CURRENT)
mkdir -p $OUT/scripts && cp -u $E5/*.py $E5/*.sh $OUT/scripts/
bash $E5/run_lane.sh smoke 2>&1 | tail -n 2 | tee -a $L
grep -q "LANE SMOKE OK" $L || { log "STOP: lane smoke failed (L-a/smoke.log)"; exit 1; }
bash $E5/run_lane.sh 2>&1 | tee -a $L
log "PART L FIRST FINISHED"
