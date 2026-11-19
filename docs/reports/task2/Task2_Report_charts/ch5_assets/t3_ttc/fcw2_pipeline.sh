#!/bin/bash
# Khang pipeline v22_pkg10 on CARLA capture_fcw_v2 (carla_fcw_protocol_v1), one run per episode, same as carla_v6_pipeline.sh (offline research).
CAP=/mnt/e/FA26AI71_Quan/carla_captures/capture_fcw_v2
until [ -f $CAP/capture_report.json ]; do sleep 30; done
PY=~/adas_object_work/.venv/bin/python; export PYTHONUTF8=1
R=/mnt/e/wt_khang_proto; G="$R/Phân chia/Khang/adas-geodepth"
export HANDOFF_ROOT=$R PYTHONPATH="$G/src:$R/src" HANDOFF_MODELS=~/khang_proto_v1/models_pkg10
export GEODEPTH_OUTPUTS=~/khang_proto_v1/carla_fcw2_outputs GEODEPTH_HOOK_CONFIG=~/khang_proto_v1/hook_safegap_nomaps.yaml
DST=/mnt/e/FA26AI71_Quan/carla_captures/pipeline_runs_fcw_v2; mkdir -p $GEODEPTH_OUTPUTS $DST
cd "$G"
for ep in $(ls "$CAP/frames"); do
  [ -d "$DST/$ep" ] && { echo "SKIP $ep"; continue; }
  echo "START $ep $(date -u +%FT%TZ)"
  before=$(ls -1 $GEODEPTH_OUTPUTS | wc -l)
  $PY scripts/run_parallel.py --images "$CAP/frames/$ep" --camera "$CAP/camera.json" --source-fps 10 --profile v22_pkg10 --tag fcw2 2>&1 | tail -1
  d=$(ls -dt $GEODEPTH_OUTPUTS/*_fcw2 | head -1)   # newest run dir (episode names contain no dots, but never trust the name)
  gzip -f "$d"/runtime/parallel/*.jsonl "$d"/hook/*.jsonl 2>/dev/null
  mkdir -p "$DST/$ep"; cp "$d"/runtime/parallel/*.jsonl.gz "$d"/hook/*.jsonl.gz "$DST/$ep"/ 2>/dev/null
  echo "END $ep $(date -u +%FT%TZ) files=$(ls $DST/$ep | wc -l)"
done
echo CARLA_FCW2_PIPELINE_DONE
