#!/bin/bash
# D4: blur faces + plates on the 597 human-labelled frames (EgoBlur Gen1+Gen2 union). Output on D: (E: is nearly full).
set -u
A=/mnt/e/FA26AI71_Quan/artifacts/lane/a73_drive_20261004
OUT=/mnt/d/FA26AI71_d4/anon_h
mkdir -p /mnt/d/FA26AI71_d4/lists
python3 -c "import json;d=json.load(open('$A/d4/human_pack_v1/frames.json'));open('/mnt/d/FA26AI71_d4/lists/human_frames.txt','w').write(''.join(f+'\n' for f in d['frames']))"
wc -l /mnt/d/FA26AI71_d4/lists/human_frames.txt
cd "/mnt/e/wt_d4/Phân chia/Integration_Triet_Khang/dataset/a73"
~/adas_exp/.venv/bin/python a73_anonymize.py --a-root $A --frames-list /mnt/d/FA26AI71_d4/lists/human_frames.txt \
  --models-dir ~/adas_object_work/models/egoblur --out-dir $OUT 2>&1 | grep -v -i warn &
PID=$!
while kill -0 $PID 2>/dev/null; do echo "$(date +%T) blurred $(wc -l < $OUT/manifest.jsonl 2>/dev/null || echo 0) / 597"; sleep 30; done
wait $PID; echo "== exit $?"
cat $OUT/summary.json
