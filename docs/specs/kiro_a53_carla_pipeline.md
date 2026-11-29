# Kiro spec — amendment 53 steps 5–6: camera / camera+radar / oracle pipelines, GT scorer, trade-off curves

Create in E:\wt_app_test: `scripts/carla/radar_fuse.py`, `scripts/carla/score_onc.py`, `scripts/carla/run_onc_pipeline.sh`,
`scripts/carla/tradeoff_onc.py`, `tests/carla/test_radar_fuse.py`, `tests/carla/test_score_onc.py`. Do not modify other files except
adding nothing to existing scripts. Do not commit. Do NOT run the full pipeline (the capture is still running and uses the GPU);
test on synthetic data and on the smoke capture `E:/carla_onc/smoke` only.

## Inputs (capture layout, see scripts/carla/carla_onc_capture.py)
`<cap>/frames/<ep>/%06d.jpg`, `<cap>/frames.jsonl`, `<cap>/radar/<ep>.jsonl` (per tick `{"t_s","points":[[v,depth,az,alt],...]}`,
v < 0 = approaching), `<cap>/actors/<ep>.jsonl` (ego + actors per tick, world frame, extents, velocities), `<cap>/episodes.jsonl`,
`<cap>/camera.json` (1280x720, fx = fy = 640, cx 640, cy 360, height 1.5 m, pitch 3 deg). GT helpers: `scripts/carla/onc_gt.py`.

## 1. Camera pipeline (run_onc_pipeline.sh, WSL venv /home/admin_mugen/adas_exp/.venv, DTT_ROOT as in E:/week_runs/a36.sh)
- frames -> `<work>/mp4/<ep>.mp4` (ffmpeg, 10 fps, libx264).
- `scripts/phone/pc_ttc_kitti.py --dtt /mnt/d/FA26AI71_pipe/Distance_TTC_v2 --weights <D-d best.pt as in a36.sh> --seqs <ep> --video <mp4>
  --sample-fps 10 --fy 640 --cx 640 --cy 360 --cam-h 1.5 --out <work>/cam_raw` (one run folder per episode).
- copy runs with `v2m_m := range_m` (as a36.sh) -> `<work>/cam_in`; ego csv per episode from actors.jsonl -> `<work>/ego/carla_<ep>.csv`
  (`video_ms,speed_mps,along_mps2,along_src`) — add a mapping `carla_<ep>` to nothing: instead pass the ego file explicitly by writing
  it as `a73_<ep>.csv`? NO: write the ego files and a calib json, and run `warn_rules_replay.py --variants base` (camera baseline) and the
  sweeps `--suppress "S9:m=M,hw=1.0"` (M in {3, 6, 9}) with `--ego-dir` / `--calib`. If warn_rules_replay cannot map CARLA run names to
  ego/calib files, use the `default` calib key and add a tiny wrapper that symlinks ego files under the expected name (do not edit
  warn_rules_replay.py). Calib: cx 640, v0 = 360 - 640 * tan(3 deg), H 1.5.

## 2. radar_fuse.py
For each camera tracks.csv row (episode, video_ms, box x1..y2): radar points of the tick at video_ms whose azimuth lies inside the
box horizontal span (az = atan((u - cx) / fx) for u = x1, x2) and altitude inside the vertical span; keep the nearest-depth cluster
(points within 3.0 m of the minimum depth among them, >= 2 points). Output per row: `radar_range_m` (median depth of the cluster),
`radar_vr_mps` (median velocity), `radar_lat_m` (median depth * sin(az)), NaN if no cluster. Write fused runs where
`range_m := radar_range_m` and `v2m_m := radar_range_m` when present (else keep camera), plus the three radar columns.
Tests: synthetic tick with a box and points on the target + ground points at velocity 0 -> picks the target; empty -> NaN.

## 3. Configurations (run_onc_pipeline.sh)
- `camera`: warn_rules_replay base on cam_in (+ S9 sweep).
- `camera_radar`: warn_rules_replay base on the fused runs, then a radar oncoming gate applied in score_onc (no replay change):
  a lead ONSET is blocked when `-radar_vr > v_ego + m` (m in {1, 2, 4, 6}) AND `radar_lat_m < -hw` (hw in {1.0, 1.5}) — record each
  sweep point; also the corridor-only gate `|radar_lat_m| > hw`.
- `oracle`: onsets = rising edges of "any actor is a GT threat" (sanity: must score 0 false, 0 missed).

## 4. score_onc.py
- GT per tick from actors.jsonl with onc_gt.threat_at (horizon 3.0 s) for every non-ego actor; `threat_now` = any actor threat;
  `ttc_min` = min onc_gt.ttc_geom.
- Onsets of a config = rising edges of the lead level (max over lead rows per video_ms, as warn_rules_replay output).
- Onset correct if threat_now within +-0.3 s of the onset, else FALSE.
- Threat event = maximal interval of threat_now; MISSED if no onset in [event_start - 0.5 s, first t with ttc_min <= 1.5 s];
  events that start with ttc_min already <= 1.5 s are counted separately (unwarnable).
- Exposure = sum of episode durations. Output json per config / sweep point: false/h (Poisson CI), events, missed (Clopper-Pearson
  CI), per scenario and per other-actor type, warning lead time (median TTC at first onset).
Tests: synthetic episode with a head-on threat and one onset 2 s before contact -> 0 false, 0 missed; onset with no threat -> 1 false;
no onset -> 1 missed.

## 5. tradeoff_onc.py
Reads all score jsons -> table + PNG plot (`docs/reports/app/carla_tradeoff_v53.png`): x = threat miss rate, y = false/h, one line per
config (camera S9 sweep, camera_radar gate sweep, oracle point). Also print the operating points with miss <= 1 / 2 / 5 % and the
amendment 53 gate check: camera_radar false/h <= 0.5 x camera false/h at miss <= 1 % (on oncoming scenarios + VN_MIX).

## Verify
pytest tests/carla -q (all green); run radar_fuse + score_onc on `E:/carla_onc/smoke` with the oracle config (needs no camera run)
and report: oracle false = 0, missed = 0; radar cluster found on what fraction of rows where the target is in view (use the
smoke actors to project the target box if no camera run exists — or skip and say so). Reply with diff summary + pytest + smoke numbers.
