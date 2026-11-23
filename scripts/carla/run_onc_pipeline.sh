#!/bin/bash
# amendment 53 steps 5-6: camera / camera+radar / oracle pipelines on the CARLA oncoming capture, GT scoring, trade-off curves.
# Run from WSL after the capture has finished (uses the GPU for the detector). Usage:
#   bash scripts/carla/run_onc_pipeline.sh            # all episodes
#   EPISODES=ep1,ep2 bash scripts/carla/run_onc_pipeline.sh
#   STEPS="score tradeoff" bash scripts/carla/run_onc_pipeline.sh   # subset of: video detect prep fuse replay score tradeoff
set -euo pipefail
export DTT_ROOT="/mnt/e/Đồ án"
PY=/home/admin_mugen/adas_exp/.venv/bin/python
PYS=${PYS:-$PY}   # python with pandas + scipy + matplotlib for fuse / score / plot
DTT=/mnt/d/FA26AI71_pipe/Distance_TTC_v2
DD=/mnt/d/FA26AI71_d4/out/E5_m1quan-5060ti_20261101/D-d/train/weights/best.pt
CAP=${CAP:-/mnt/e/carla_onc/capture_onc_v1}
W=${WORK:-/mnt/e/week_runs/a53}
REPO=/mnt/e/wt_app_test
STEPS=${STEPS:-"video detect prep fuse replay score tradeoff"}
S9_M="3 6 9"
cd "$REPO"
mkdir -p "$W"/{mp4,cam_raw,cam_in,ego,fused_in,replay,scores,gt_cache}
want() { [[ " $STEPS " == *" $1 "* ]]; }

# episodes with a finished frame folder (DONE marker), optionally restricted by $EPISODES
"$PYS" - "$CAP" "${EPISODES:-}" > "$W/episodes.txt" <<'EOF'
import json, sys
from pathlib import Path
cap, only = Path(sys.argv[1]), {e for e in sys.argv[2].split(",") if e}
for line in open(cap / "episodes.jsonl", encoding="utf-8"):
    if line.strip():
        e = json.loads(line)["episode"]
        if (not only or e in only) and (cap / "frames" / e / "DONE").is_file():
            print(e)
EOF
echo "episodes: $(wc -l < "$W/episodes.txt")"

if want video; then   # 1. frames -> 10 fps H.264
  while read -r ep; do
    [ -s "$W/mp4/$ep.mp4" ] && continue
    ffmpeg -nostdin -y -loglevel error -framerate 10 -i "$CAP/frames/$ep/%06d.jpg" -c:v libx264 -pix_fmt yuv420p "$W/mp4/$ep.mp4"
  done < "$W/episodes.txt"
fi

if want detect; then   # 2. detector + tracker + EKF TTC, one run folder per episode
  while read -r ep; do
    [ -s "$W/cam_raw/pcD1ekfh_$ep/tracks.csv" ] && continue
    $PY scripts/phone/pc_ttc_kitti.py --dtt $DTT --weights $DD --seqs "$ep" --video "$W/mp4/$ep.mp4" \
      --sample-fps 10 --fy 640 --cx 640 --cy 360 --cam-h 1.5 --out "$W/cam_raw" < /dev/null >> "$W/detect.log" 2>&1 || echo "detect $ep FAIL"
  done < "$W/episodes.txt"
fi

if want prep; then   # 3. cam_in (v2m_m := range_m), ego csvs, calib; run folders T_<id> so warn_rules_replay finds a73_<id>.csv
  "$PYS" - "$CAP" "$W" <<'EOF'
import json, math, os, re, shutil, sys
from pathlib import Path
import pandas as pd
cap, w = Path(sys.argv[1]), Path(sys.argv[2])
cam_in, ego_dir = w / "cam_in", w / "ego"
for ep in (l.strip() for l in open(w / "episodes.txt", encoding="utf-8") if l.strip()):
    src = w / "cam_raw" / f"pcD1ekfh_{ep}"
    if not (src / "tracks.csv").is_file():
        print("no camera run for", ep); continue
    safe = re.sub(r"[^0-9A-Za-z]", "x", ep)
    dst = cam_in / f"T_{safe}"; dst.mkdir(parents=True, exist_ok=True)
    for f in ("headless.json", "run.json"):
        shutil.copy(src / f, dst / f)
    tr = pd.read_csv(src / "tracks.csv"); tr["v2m_m"] = tr["range_m"]; tr.to_csv(dst / "tracks.csv", index=False)
    rows = [json.loads(l) for l in open(cap / "actors" / f"{ep}.jsonl", encoding="utf-8") if l.strip()]
    t, v = [], []
    for r in rows:
        e = next((a for a in r["actors"] if a.get("ego")), None)
        t.append(round(r["t_s"] * 1000)); v.append(float("nan") if e is None else e["speed_mps"])
    df = pd.DataFrame({"video_ms": t, "speed_mps": v})
    dt = df["video_ms"].diff().median() / 1000.0 if len(df) > 1 else 0.1
    df["along_mps2"] = df["speed_mps"].diff() / dt
    df.loc[0, "along_mps2"] = 0.0
    df["along_src"] = "diff"
    carla_csv = ego_dir / f"carla_{ep}.csv"
    df.to_csv(carla_csv, index=False)
    link = ego_dir / f"a73_{safe}.csv"
    if link.is_symlink() or link.exists():
        link.unlink()
    try:
        os.symlink(carla_csv.name, link)
    except OSError:
        shutil.copy(carla_csv, link)
cam = json.load(open(cap / "camera.json", encoding="utf-8"))
v0 = cam["cy"] - cam["fy"] * math.tan(math.radians(abs(cam["camera_pitch_deg"])))
json.dump({"cx": cam["cx"], "v0": v0, "H": cam["camera_height_m"]}, open(w / "calib.json", "w"))
EOF
fi

if want fuse; then   # 4. radar fusion
  $PYS scripts/carla/radar_fuse.py --runs "$W/cam_in" --radar-dir "$CAP/radar" --camera "$CAP/camera.json" --out "$W/fused_in" > "$W/fuse.json"
fi

if want replay; then   # 5. warning rules: camera base + S9 sweep, camera_radar base (radar gate is applied in score_onc)
  $PY scripts/phone/warn_rules_replay.py --runs "$W/cam_in" --out "$W/replay/camera_base" --variants base >> "$W/replay.log" 2>&1
  for M in $S9_M; do
    $PY scripts/phone/warn_rules_replay.py --runs "$W/cam_in" --out "$W/replay/camera_S9_m$M" --variants base \
      --suppress "S9:m=$M,hw=1.0" --ego-dir "$W/ego" --calib "$W/calib.json" >> "$W/replay.log" 2>&1
  done
  $PY scripts/phone/warn_rules_replay.py --runs "$W/fused_in" --out "$W/replay/camera_radar_base" --variants base >> "$W/replay.log" 2>&1
fi

if want score; then   # 6. GT scoring
  S="$PYS scripts/carla/score_onc.py --cap $CAP --out-dir ${SCORES:-$W/scores} --gt-cache ${GTC:-$W/gt_cache} ${SCORE_EXTRA:-}"
  $S --config oracle
  $S --config camera --point base --runs "$W/replay/camera_base"
  for M in $S9_M; do $S --config camera --point "S9_m${M}_hw1" --runs "$W/replay/camera_S9_m$M"; done
  $S --config camera_radar --gate-sweep --runs "$W/replay/camera_radar_base"
fi

if want tradeoff; then
  $PYS scripts/carla/tradeoff_onc.py --scores "${SCORES:-$W/scores}" --png ${PNG:-docs/reports/app/carla_tradeoff_v53.png} | tee "${SCORES:-$W/scores}/tradeoff.txt"
fi
echo "ONC PIPELINE DONE $(date +%T)"
