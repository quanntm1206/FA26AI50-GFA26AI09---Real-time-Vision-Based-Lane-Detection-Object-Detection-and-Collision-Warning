#!/bin/bash
PY=~/adas_object_work/.venv/bin/python
A=/mnt/e/FA26AI71_Quan/artifacts/t3_ttc_fcw_carla_20261016; C=/mnt/e/FA26AI71_Quan/carla_captures
cd $A && $PY fa_events.py --fcw2 $C/capture_fcw_v2/frames.jsonl $C/pipeline_runs_fcw_v2 \
  --fa $C/capture_v6/frames.jsonl $C/pipeline_runs_v6_full \
  --fa /mnt/c/safegap_carla/capture_v2/frames.jsonl ~/khang_proto_v1/carla_safegap_outputs \
  --fa-glob '*_carla' --fa-exclude _fps0 --out $A/fa_events_v1.json
