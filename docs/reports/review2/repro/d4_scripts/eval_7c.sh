#!/bin/bash
# D4-7c A73 evaluation (pre-registered: docs/reports/review2/d4_7c_preregistration.md). Same protocol as every model:
# a73_eval_predict @960 FP16 conf 0.05; score conf >= 0.25, IoU 0.5, auto-mislocalized 0.1, remap off/on, GT3 truth
# (merged unjudged reviews of eval_taskC_<fold>/merged). Runs trained on fold A are tested on fold B and vice versa.
# Usage: eval_7c.sh predict | score | page        (re-run when more runs arrive; finished preds are skipped)
set -eu
PY=~/adas_object_work/.venv/bin/python
PKG="/mnt/e/wt_d4/Phân chia/Integration_Triet_Khang"; cd "$PKG/machine/exp"
A=/mnt/e/FA26AI71_Quan/artifacts/lane/a73_drive_20261004; R=$A/eval_review_v1; H=$A/d4/human_pack_v1; D=/mnt/d/FA26AI71_d4
REV=("$R/exports/a73_eval_review_p01_partial51.json" $R/exports/drive_20261020/a73_eval_review_p*.json)
COMMON=(--a-root $A --objects $A/objects_v2/object_frames.jsonl --union $R/eval_union.jsonl --reviews "${REV[@]}" --human-frames $H/frames.json)
W=$D/eval_7c
case "$1" in
  predict)
    mkdir -p $W/no_runs; cp -f $D/eval_taskC/frames_test_*.txt $W/
    BL=()
    for r in $D/runs_7c/d4_7c_fold*_s*_maskon $D/results_7c/*/d4_7c_fold*_s*_maskon; do
      [ -f $r/result.json ] || continue
      RJ=$r/result.json; [ -f $r/result_local.json ] && RJ=$r/result_local.json   # remote run: best_pt path rewritten, sha kept
      n=$(basename $r); f=${n#d4_7c_fold}; f=${f:0:1}; s=${n#*_s}; s=${s%%_*}
      BL+=(--baselines d47c_${f}s${s}=$RJ)
    done
    echo "runs: ${BL[*]}"
    $PY d4_eval.py predict "${COMMON[@]}" --work $W --runs $W/no_runs "${BL[@]}"
    for b in "${BL[@]}"; do case $b in --baselines) ;; *) n=${b%%=*}
      for f in A B; do [ -s $W/preds/${n}_test$f.jsonl ] || { echo "FAIL missing preds $n test$f"; exit 1; }; done ;; esac; done
    ls $W/preds ;;
  score)
    for f in A B; do
      [ $f = A ] && TR=B || TR=A           # test fold f <- runs trained on the other fold
      S=${W}_$f; mkdir -p $S/preds; cp -f $W/frames_test_*.txt $S/
      cp -f $W/preds/d47c_${TR}s*_test$f.jsonl $S/preds/ 2>/dev/null || { echo "no runs for test fold $f"; continue; }
      cp -n $D/eval_base_$f/preds/d1_rfs_test$f.jsonl $S/preds/ 2>/dev/null || true   # sanity: must equal GT3 D1 s17
      $PY d4_eval.py score "${COMMON[@]}" --work $S --unjudged-union $D/eval_taskC_$f/merged/union.jsonl \
        --unjudged-reviews $D/eval_taskC_$f/merged/review.json --min-conf 0.25 --remap off on --auto-mislocalized 0.1 | tail -n 1
    done ;;
  page)
    for f in A B; do
      S=${W}_$f; [ -d $S/unjudged ] || continue; P=$S/pages; mkdir -p $P; U=()
      for j in $S/unjudged/d47c_*_test$f.jsonl; do [ -f $j ] && U+=("$(basename $j .jsonl)=$j"); done
      [ ${#U[@]} -gt 0 ] || continue
      $PY "$PKG/dataset/a73/a73_eval_review.py" html-unjudged --a-root $A --out $P/uj_7c_$f.html \
          --page-label uj7c_$f --min-conf 0.25 --auto-mislocalized 0.1 --unjudged "${U[@]}"
      $PY "$PKG/dataset/a73/a73_review_draw.py" --html $P/uj_7c_$f.html --out $P/uj_7c_${f}_draw.html
      python3 -c "import sys,json;r=[json.loads(l) for l in open(sys.argv[1]) if l.strip()];print('fold',sys.argv[2],'frames',len(r),'boxes',sum(len(x.get('clusters') or []) for x in r))" $P/uj_7c_$f.html.union.jsonl $f
    done ;;
  *) echo "unknown step $1"; exit 2 ;;
esac
