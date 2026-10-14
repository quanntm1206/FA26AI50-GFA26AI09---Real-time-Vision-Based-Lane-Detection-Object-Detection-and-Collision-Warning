#!/usr/bin/env bash
# H4 v2 Town06 one-shot capture sessions (adapted from du_town13x_oneshot_20261003/run_sessions.sh).
# Reads chosen routes from route_probe_town06_v2.json; one CARLA session per (weather, road).
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
B=/e/FA26AI71_Quan/artifacts/lane/intrusion_next
S=$B/ec_rv3_h4v2_town06_run
P=$B/ch_near_wheel_pipeline_20261002
T13=$B/du_town13x_oneshot_20261003
PROBE=${PROBE:-$HERE/route_probe_town06_v2.json}
[ -e "$PROBE" ] || { echo "missing probe $PROBE"; exit 2; }
export PYTHONPATH=E:/FA26AI71_Quan/envs/carla_eval_py312
mkdir -p "$S"
ROADS=$(python -c "import json;d=json.load(open(r'$PROBE',encoding='utf-8'));print(' '.join(str(r['road_id']) for r in d.get('chosen') or d.get('picked') or []))")
[ -n "$ROADS" ] || { echo "no chosen routes in probe"; exit 2; }
first=""
for w in ClearNoon WetCloudySunset; do for r in $ROADS; do
  D=$S/sess_${w}_r$r; mkdir -p "$D"
  cp "$T13/run_startup_v3.ps1" "$T13/rpc_probe_v2.py" "$T13/restore_v1.ps1" "$D/" 2>/dev/null || true
  [ -e "/e/lane_rv2_v3/test_town06_${w}_r$r/capture_report.json" ] && continue
  [ -z "$first" ] && first=$D
  for try in 1 2 3 4 5; do
    powershell -NoProfile -ExecutionPolicy Bypass -File "$D/run_startup_v3.ps1" > "$D/orchestrator_stdout.log" 2>&1
    st=$(python -c "import json;print(json.load(open(r'$(cygpath -w $D)/decision_v1.json',encoding='utf-8-sig'))['status'])" 2>/dev/null || echo missing)
    [ "$st" != "no_go_workload_not_idle" ] && break
    mkdir -p "$D/refused_$try"; mv "$D"/decision_v1.json "$D"/state_before_v1.json "$D"/orchestrator_stdout.log "$D/refused_$try/" 2>/dev/null
    sleep 60
  done
  [ "${st#go_}" = "$st" ] && { echo "$w r$r startup $st -> skipped"; continue; }
  echo "$w r$r startup $st"
  cd "$P" || exit 1
  CH_CLIENT_TIMEOUT=300 CH_CAPTURE_PROTOCOL=protocol_ch_v15r${r}_$w.json \
    python -X utf8 capture_ch_r6.py --split test --run-root "E:/lane_rv2_v3/test_town06_${w}_r$r" > "$D/capture.log" 2>&1
  echo "$w r$r exit=$?"; grep -h 'RuntimeError' "$D/capture.log" | head -1
  taskkill.exe //F //IM CarlaUE4-Win64-Shipping.exe > /dev/null 2>&1
  taskkill.exe //F //IM CarlaUE4.exe > /dev/null 2>&1
  sleep 10
done; done
if [ -n "$first" ] && [ -e "$first/restore_v1.ps1" ]; then
  cd "$first" && powershell -NoProfile -ExecutionPolicy Bypass -File restore_v1.ps1
fi
