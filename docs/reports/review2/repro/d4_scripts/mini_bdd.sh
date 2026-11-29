#!/bin/bash
# Mini BDD (700 train + 200 val, first files by name) for the Docker rehearsal on Quan's PC (D: has no room for the full pack).
set -eu
S=~/adas_object_work/datasets/bdd100k_det_yolo
D=/mnt/d/d4_work/data/bdd100k_det_yolo
mkdir -p $D/images/train $D/images/val $D/labels/train $D/labels/val
for sp in train:700 val:200; do
  s=${sp%%:*}; n=${sp##*:}
  ls $S/images/$s | head -n $n | while read f; do
    cp $S/images/$s/$f $D/images/$s/; b=${f%.*}; [ -f $S/labels/$s/$b.txt ] && cp $S/labels/$s/$b.txt $D/labels/$s/ || true
  done
done
sed -e "s#^path:.*#path: /data/bdd100k_det_yolo#" $S/data.yaml > $D/data_container.yaml
cat $D/data_container.yaml | head -4
du -sh $D
