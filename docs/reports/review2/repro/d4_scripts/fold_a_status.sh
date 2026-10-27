#!/bin/bash
# Fold-A training status: per job last results.csv row (epoch, mAP50, mAP50-95), done flags, live log tail.
R=/mnt/d/FA26AI71_d4/runs_foldA
cd $R || exit 1
for d in d4_fold*; do
  [ -d "$d" ] || continue
  if [ -f "$d/result.json" ]; then echo "$d DONE"; continue; fi
  if [ -f "$d/results.csv" ]; then
    head -1 "$d/results.csv" | tr -s ' ' > /tmp/h; echo "$d $(tail -1 "$d/results.csv" | tr -s ' ')"
  else echo "$d (epoch 1 in progress, no results.csv yet)"; fi
done
cat /tmp/h 2>/dev/null
L=$(ls -t logs/*.log 2>/dev/null | head -1); echo "log: $L"
tail -c 600 "$L" | tr '\r' '\n' | grep -v '^\s*$' | tail -2
