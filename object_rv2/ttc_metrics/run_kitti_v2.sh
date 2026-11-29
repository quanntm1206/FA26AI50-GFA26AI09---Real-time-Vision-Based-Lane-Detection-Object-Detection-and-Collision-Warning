#!/bin/bash
# KITTI detector-only TTC metrics v2 (predicted scale-TTC capped at 20 s), predictions reused from kitti_preds cache
cd /mnt/e/wt_d4/object_rv2/ttc_metrics
P=/home/admin_mugen/adas_object_work/.venv/bin/python; K=/home/admin_mugen/khang_proto_v1
$P box_for_ttc.py --model base=$K/models_pkg10/result_yolov8s_seed17.json --model d1=$K/models_d1/result_yolov8s_seed17.json \
  --model d4=/mnt/d/FA26AI71_d4/runs_foldA/d4_foldA_s17_maskon/weights/best.pt \
  --model d47c=/mnt/d/FA26AI71_d4/runs_7c/d4_7c_foldA_s17_maskon/weights/best.pt \
  --out /mnt/d/FA26AI71_d4/w0/box_for_ttc_v2.json > /mnt/d/FA26AI71_d4/w0/box_for_ttc_v2.log 2>&1 || { tail -5 /mnt/d/FA26AI71_d4/w0/box_for_ttc_v2.log; exit 1; }
$P - <<'EOF'
import json
d = json.load(open('/mnt/d/FA26AI71_d4/w0/box_for_ttc_v2.json'))
for k, m in d['models'].items():
    print(k, 'ttc_mae', round(m['ttc_mae_s'], 3), 'ttc_median', round(m['ttc_median_s'], 3), 'jitter', round(m['jitter_rms'], 4), 'fp_front/min', round(m['fp_front_per_min'], 1))
for k, m in d['diff_vs_first'].items():
    print(k, {x: (round(v['mean'], 3), [round(c, 3) for c in v['ci95']]) for x, v in m.items()})
EOF
