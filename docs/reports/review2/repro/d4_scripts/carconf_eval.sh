#!/bin/bash
# Per-class confidence policy: car >= T, every other class >= 0.25. Scored with the T15/T17 fold-B settings
# (unjudged review applied, auto-mislocalized 0.1, remap rider-only for D4.1 / on for D1).
set -u
PY=~/adas_object_work/.venv/bin/python
PKG="/mnt/e/wt_d4/Phân chia/Integration_Triet_Khang"
A=/mnt/e/FA26AI71_Quan/artifacts/lane/a73_drive_20261004
R=$A/eval_review_v1; H=$A/d4/human_pack_v1
SRC=/mnt/d/FA26AI71_d4/eval_d41
UJ=/mnt/d/FA26AI71_d4/eval_d4_c025_auto
REV=("$R/exports/a73_eval_review_p01_partial51.json" $R/exports/drive_20261020/a73_eval_review_p*.json)
for T in 0.25 0.15 0.10; do
  W=/mnt/d/FA26AI71_d4/eval_carconf/t$T; mkdir -p $W/preds
  cp $SRC/frames_test_*.txt $W/
  for m in d1_rfs_testB d41_foldA_s17_maskon d41_foldA_s29_maskon d41_foldA_s43_maskon; do
    $PY - "$SRC/preds/$m.jsonl" "$W/preds/$m.jsonl" "$T" <<'EOF'
import json, sys
src, dst, t = sys.argv[1], sys.argv[2], float(sys.argv[3])
with open(src) as f, open(dst, "w") as g:
    for line in f:
        r = json.loads(line)
        r["models"] = {k: [p for p in v if p["confidence"] >= (t if p["label"] == "car" else 0.25)] for k, v in r["models"].items()}
        g.write(json.dumps(r) + "\n")
EOF
  done
  cp $SRC/preds/*.meta.json $W/preds/ 2>/dev/null
  cd "$PKG/machine/exp"
  $PY d4_eval.py score --a-root $A --objects $A/objects_v2/object_frames.jsonl --union $R/eval_union.jsonl \
    --reviews "${REV[@]}" --human-frames $H/frames.json --work $W \
    --unjudged-union $UJ/pages/unjudged_B.html.union.jsonl --unjudged-reviews $UJ/exports/a73_eval_review_puj_B.json \
    --min-conf 0 --remap on rider-only --auto-mislocalized 0.1 > $W/score.log 2>&1
  echo "== T=$T exit $?"
done
