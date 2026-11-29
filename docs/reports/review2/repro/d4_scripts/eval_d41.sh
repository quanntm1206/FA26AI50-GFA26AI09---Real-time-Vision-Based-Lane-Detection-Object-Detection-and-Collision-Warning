#!/bin/bash
# Score D4.1 on fold B, then compare corrected per-class AP with D4 mask-on and D1.
set -euo pipefail
PY="$HOME/adas_object_work/.venv/bin/python"
ROOT="/mnt/e/wt_d4/Phân chia/Integration_Triet_Khang"
EVAL="$ROOT/machine/exp/d4_eval.py"
A=/mnt/e/FA26AI71_Quan/artifacts/lane/a73_drive_20261004
R=$A/eval_review_v1
H=$A/d4/human_pack_v1
W=/mnt/d/FA26AI71_d4/eval_d41
OLD=/mnt/d/FA26AI71_d4/eval_d4_final_B/preds
UJ=/mnt/d/FA26AI71_d4/eval_d4_c025_auto
RUNS=/mnt/d/FA26AI71_d4/runs_foldA_d41

REVIEWS=("$R/exports/a73_eval_review_p01_partial51.json")
shopt -s nullglob
for f in "$R"/exports/drive_20261020/a73_eval_review_p*.json; do
  REVIEWS+=("$f")
done
shopt -u nullglob

COMMON=(
  --a-root "$A"
  --objects "$A/objects_v2/object_frames.jsonl"
  --union "$R/eval_union.jsonl"
  --reviews "${REVIEWS[@]}"
  --human-frames "$H/frames.json"
  --work "$W"
)
SCORE_EXTRA=(
  --min-conf 0.25
  --auto-mislocalized 0.1
  --unjudged-union "$UJ/pages/unjudged_B.html.union.jsonl"
  --unjudged-reviews "$UJ/exports/a73_eval_review_puj_B.json"
)

"$PY" "$EVAL" frames "${COMMON[@]}"
"$PY" "$EVAL" predict "${COMMON[@]}" --runs "$RUNS"
"$PY" "$EVAL" score "${COMMON[@]}" "${SCORE_EXTRA[@]}"
"$PY" "$EVAL" score "${COMMON[@]}" --remap rider-only "${SCORE_EXTRA[@]}"
"$PY" "$EVAL" unjudged-page "${COMMON[@]}" --fold B --min-conf 0.25 --auto-mislocalized 0.1
draw="$W/pages/unjudged_B_draw.html"
dest="$W/pages/unjudged_B_d41_draw.html"
if [[ -f "$draw" && ! -f "$dest" ]]; then
  mv "$draw" "$dest"
fi

mkdir -p "$W/preds"
for name in d4_foldA_s17_maskon d4_foldA_s29_maskon d4_foldA_s43_maskon d1_rfs_testB; do
  if [[ ! -f "$W/preds/$name.jsonl" ]]; then
    cp -a "$OLD/$name.jsonl" "$W/preds/$name.jsonl"
  fi
done
"$PY" "$EVAL" score "${COMMON[@]}" "${SCORE_EXTRA[@]}"
"$PY" "$EVAL" score "${COMMON[@]}" --remap rider-only "${SCORE_EXTRA[@]}"

"$PY" "/mnt/d/FA26AI71_d4/scripts/report_d41_gap.py"
echo "draw $dest"
