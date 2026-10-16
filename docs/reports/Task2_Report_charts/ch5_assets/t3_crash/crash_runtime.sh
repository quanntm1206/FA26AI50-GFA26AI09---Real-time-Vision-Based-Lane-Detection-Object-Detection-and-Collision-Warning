#!/bin/bash
# crash_closed_loop_v1: run the real-time runtime (--fcw-scale, base-branch code) on every episode of a pass-1 capture.
#   bash crash_runtime.sh <capture dir (WSL path)> <tag>
CAP="$1"; TAG="$2"
PY=~/adas_object_work/.venv/bin/python; export PYTHONUTF8=1
R="/mnt/e/Đồ án/FA26AI71_Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance"
K=/mnt/e/wt_khang_proto; G="$K/Phân chia/Khang/adas-geodepth"
export HANDOFF_ROOT="$R" PYTHONPATH="$G/src:$K/src:$K/Phân chia/Integration_Triet_Khang" HANDOFF_MODELS=~/khang_proto_v1/models_pkg10
export GEODEPTH_OUTPUTS=~/crash_outputs/$TAG GEODEPTH_HOOK_CONFIG=~/khang_proto_v1/hook_safegap_nomaps.yaml
mkdir -p $GEODEPTH_OUTPUTS; cd "$G"
for ep in $(ls "$CAP/frames"); do
  ls -d $GEODEPTH_OUTPUTS/*_par_${ep%.*}*_$TAG >/dev/null 2>&1 && continue
  $PY scripts/run_parallel.py --images "$CAP/frames/$ep" --camera "$CAP/camera.json" --source-fps 10 --profile v22_pkg10 --tag $TAG --fcw-scale 2>&1 | tail -1
done
echo "CRASH_RUNTIME_DONE $TAG $(ls -d $GEODEPTH_OUTPUTS/*_$TAG | wc -l)"
