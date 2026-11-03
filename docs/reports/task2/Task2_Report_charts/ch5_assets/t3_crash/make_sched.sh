#!/bin/bash
cd /mnt/e/FA26AI71_Quan/artifacts/crash_eval_20261016
for s in highway ped; do for b in 1.0 0.4; do
  ~/adas_object_work/.venv/bin/python warn_times.py --cap /mnt/d/FA26AI71_crash/crash_dev_${s}_v1_p1 --runs "$HOME/crash_outputs/dev_${s}/*" --thr 3.5 --strict --brake $b \
    --out /mnt/d/FA26AI71_crash/sched_dev_${s}_b$b.json --oracle /mnt/d/FA26AI71_crash/oracle_dev_${s}_b$b.json --detail /mnt/d/FA26AI71_crash/detail_dev_${s}.json > /dev/null
done; done
for f in /mnt/d/FA26AI71_crash/sched_dev_*.json /mnt/d/FA26AI71_crash/oracle_dev_*.json; do echo "$f $(python3 -c "import json;print(len(json.load(open('$f'))))")"; done