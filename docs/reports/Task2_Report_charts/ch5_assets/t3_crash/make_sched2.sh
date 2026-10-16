#!/bin/bash
cd /mnt/e/FA26AI71_Quan/artifacts/crash_eval_20261016
for sp in test dev; do for s in highway ped; do
  [ $sp = dev ] && [ $s = highway ] && continue
  for b in 1.0 0.4; do
    ~/adas_object_work/.venv/bin/python warn_times.py --cap /mnt/d/FA26AI71_crash/crash_${sp}_${s}_v1_p1 --runs "$HOME/crash_outputs/${sp}_${s}/*" --thr 3.5 --strict --brake $b \
      --out /mnt/d/FA26AI71_crash/sched_${sp}_${s}_b$b.json --oracle /mnt/d/FA26AI71_crash/oracle_${sp}_${s}_b$b.json --detail /mnt/d/FA26AI71_crash/detail_${sp}_${s}.json > /dev/null
  done
done; done
for f in /mnt/d/FA26AI71_crash/sched_test_*.json /mnt/d/FA26AI71_crash/sched_dev_ped_*.json /mnt/d/FA26AI71_crash/oracle_test_*b1.0.json; do echo "$f $(python3 -c "import json;print(len(json.load(open('$f'))))")"; done