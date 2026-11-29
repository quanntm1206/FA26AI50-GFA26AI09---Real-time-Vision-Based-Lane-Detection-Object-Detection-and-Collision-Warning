#!/bin/bash
# fcw_scale_a73_false_alarm_v1: 10 Hz frames of first 600 s of 3 A73 clips -> runtime with --fcw-scale.
PY=~/adas_object_work/.venv/bin/python; export PYTHONUTF8=1
R=/mnt/e/wt_cursor; K=/mnt/e/wt_khang_proto; G="$K/Phân chia/Khang/adas-geodepth"
export HANDOFF_ROOT=$R PYTHONPATH="$G/src:$K/src:$K/Phân chia/Integration_Triet_Khang" HANDOFF_MODELS=~/khang_proto_v1/models_pkg10
export GEODEPTH_OUTPUTS=~/fcwa73_outputs GEODEPTH_HOOK_CONFIG=~/khang_proto_v1/hook_safegap_nomaps.yaml
SRC=/mnt/e/A73_raw/drive_20261004/raw/Movies/LaneTeach
CAMD="$K/Phân chia/Integration_Triet_Khang/quan_provides/camera_profiles/a73"
FR=/mnt/e/FA26AI71_Quan/a73_10hz
mkdir -p $GEODEPTH_OUTPUTS $FR; cd "$G"
for c in 20261004_090054 20261004_100056 20261004_122655; do
  if [ ! -f $FR/$c/.done ]; then
    mkdir -p $FR/$c
    ffmpeg -hide_banner -loglevel error -y -t 600 -i $SRC/LaneTeach_$c.mp4 -vf fps=10 -q:v 3 $FR/$c/${c}_%06d.jpg && touch $FR/$c/.done
    echo "FRAMES $c $(ls $FR/$c | wc -l)"
  fi
  ls -d $GEODEPTH_OUTPUTS/*_par_${c}_fcwa73 >/dev/null 2>&1 && { echo "SKIP $c"; continue; }
  echo "RUN $c $(date +%T)"
  $PY scripts/run_parallel.py --images $FR/$c --camera "$CAMD/$c.json" --source-fps 10 --profile v22_pkg10 --tag fcwa73 --fcw-scale 2>&1 | tail -1
done
echo FCWA73_DONE
