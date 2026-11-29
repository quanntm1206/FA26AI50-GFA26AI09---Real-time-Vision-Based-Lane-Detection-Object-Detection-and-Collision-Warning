#!/bin/bash
SRC=/mnt/e/A73_raw/drive_20261004/raw/Movies/LaneTeach; FR=/mnt/d/FA26AI71_crash/a73_10hz_test
for c in 20261004_082052 20261004_092055 20261004_124656; do
  [ -f $FR/$c/.done ] && continue
  mkdir -p $FR/$c; ffmpeg -hide_banner -loglevel error -y -t 600 -i $SRC/LaneTeach_$c.mp4 -vf fps=10 -q:v 3 $FR/$c/${c}_%06d.jpg && touch $FR/$c/.done
  echo "FRAMES $c $(ls $FR/$c | wc -l)"
done