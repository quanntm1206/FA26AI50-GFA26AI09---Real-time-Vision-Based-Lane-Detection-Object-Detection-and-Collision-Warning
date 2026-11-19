#!/bin/bash
# D4: blur faces + plates (EgoBlur Gen1+Gen2 union, sign/light labels protected) for the training pack.
# human 597 -> F:/d4/anon_h_v2 ; silver 6064 -> F:/d4/anon_s . Output on F: (USB) because D:/E: are nearly full.
set -u
A=/mnt/e/FA26AI71_Quan/artifacts/lane/a73_drive_20261004
L=/mnt/d/FA26AI71_d4/lists
M=~/adas_object_work/models/egoblur
PY=~/adas_exp/.venv/bin/python
mkdir -p /mnt/f/d4
cd "/mnt/e/wt_d4/Phân chia/Integration_Triet_Khang/dataset/a73"
run() {  # name frames protect out total
  $PY a73_anonymize.py --a-root $A --frames-list $2 --models-dir $M --protect $3 --out-dir $4 2>&1 | grep -v -i warn &
  P=$!
  while kill -0 $P 2>/dev/null; do echo "$(date +%T) [$1] $(wc -l < $4/manifest.jsonl 2>/dev/null || echo 0) / $5"; sleep 60; done
  wait $P; echo "== [$1] exit $?"; cat $4/summary.json; echo
}
run human $L/human_frames.txt $L/protect_human.json /mnt/f/d4/anon_h_v2 597
run silver /mnt/d/FA26AI71_d4/silver_v3/frames.txt $L/protect_silver.json /mnt/f/d4/anon_s 6064
