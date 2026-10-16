#!/bin/bash
# crash_closed_loop_v1 TEST: runtime with the selected rule as runtime flags (--fcw-scale, threshold 3.5 default, --fcw-lead-source
# lane+corridor-strict; code = cursor/fcw-corridor-lead 59a2ae4) on every episode of a capture, or on A73 frame folders.
#   bash crash_runtime_test.sh carla <capture dir> <tag>      |   bash crash_runtime_test.sh a73 <frames root> <tag>
MODE="$1"; SRC="$2"; TAG="$3"
PY=~/adas_object_work/.venv/bin/python; export PYTHONUTF8=1
R=/mnt/e/wt_cursor_fcw2; K=/mnt/e/wt_khang_proto; G="$K/Phân chia/Khang/adas-geodepth"
export HANDOFF_ROOT="$R" PYTHONPATH="$G/src:$K/src:$K/Phân chia/Integration_Triet_Khang" HANDOFF_MODELS=~/khang_proto_v1/models_pkg10
export GEODEPTH_OUTPUTS=~/crash_outputs/$TAG GEODEPTH_HOOK_CONFIG=~/khang_proto_v1/hook_safegap_nomaps.yaml
FL="--fcw-scale --fcw-lead-source lane+corridor-strict"
CAMD="$K/Phân chia/Integration_Triet_Khang/quan_provides/camera_profiles/a73"
mkdir -p $GEODEPTH_OUTPUTS; cd "$G"
if [ "$MODE" = carla ]; then
  for ep in $(ls "$SRC/frames"); do
    ls -d $GEODEPTH_OUTPUTS/*_par_${ep%.*}*_$TAG >/dev/null 2>&1 && continue
    $PY scripts/run_parallel.py --images "$SRC/frames/$ep" --camera "$SRC/camera.json" --source-fps 10 --profile v22_pkg10 --tag $TAG $FL 2>&1 | tail -1
  done
else
  for c in $(ls "$SRC"); do
    ls -d $GEODEPTH_OUTPUTS/*_par_${c}_$TAG >/dev/null 2>&1 && continue
    $PY scripts/run_parallel.py --images "$SRC/$c" --camera "$CAMD/$c.json" --source-fps 10 --profile v22_pkg10 --tag $TAG $FL 2>&1 | tail -1
  done
fi
echo "CRASH_RUNTIME_TEST_DONE $TAG $(ls -d $GEODEPTH_OUTPUTS/*_$TAG | wc -l)"
