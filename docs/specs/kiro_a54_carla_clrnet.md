# Kiro spec — amendment 54: CLRNet lanes on the CARLA capture + lane-aware lead=geo_hold mirror

Create in E:\wt_app_test: `scripts/carla/carla_lanes_clrnet.py`, `scripts/phone/geo_hold_lanes_replay.py`,
`tests/carla/test_carla_lanes_clrnet.py`, `tests/phone/test_geo_hold_lanes_replay.py` (or `tests/carla/` if tests/phone does not exist).
Do not modify existing files. Do not commit. Read `docs/reports/app/app_fps_protocol_v1.json` -> `amendment_54` first.

## 1. carla_lanes_clrnet.py (Windows Python 3.12, onnxruntime; GPU provider if available, else CPU)
- Inputs: `--cap E:/carla_onc/capture_onc_v2` (frames `<cap>/frames/<ep>/%06d.jpg`, 10 Hz, frame k at video_ms = k*100 — verify
  against `<cap>/frames.jsonl` t_s and the camera run `tracks.csv` video_ms of `E:/week_runs/a53v2b/cam_raw/pcD1ekfh_<ep>`), `--episodes`
  (file with one episode per line, default all with DONE), `--clrnet E:/FA26AI71_Quan/transfer/int01_pack/models/lane_onnx/clrnet-r18.onnx`,
  `--out <dir>` -> `<out>/<ep>/lanes.csv` + `<out>/<ep>/metrics.csv`. Resume: skip episodes whose lanes.csv exists.
- Model input: reuse the exact preprocessing + decode of `scripts/lane/a73_pseudo_labels.py` / amendment 46 (CULane 1640x590 geometry,
  CUT 270, 800x320, BGR, `adas_baselines.lane.rv3.clrnet_decode`, conf 0.4). The CARLA camera is 1280x720 landscape with the horizon at
  v0 = 360 - 640*tan(3 deg) ≈ 326 px. Crop choice (document it in the module docstring and in the json summary): take the full-width
  band whose CUT-row maps near the horizon, i.e. rows [top, 720) with top chosen so that row (top + 270/590*(720-top)) ≈ v0 - 10,
  resize that band to 1640x590 CULane geometry before the CUT, as the A73 path does with app_crop. Map decoded lane points back to
  1280x720 full-frame pixels.
- lanes.csv format exactly as the phone (`seq,video_ms,img_w,img_h,n_lanes,lanes,vp_x,vp_y`; lanes = `x:y;x:y|...` full-frame px,
  points ordered bottom -> top as the phone file; vp_x/vp_y = intersection of the two ego lanes if both exist else empty). metrics.csv:
  `t_ns,lane_seq` with t_ns = video_ms * 1e6 (same t_ns as the camera tracks.csv) and lane_seq = the seq of that frame (one lane
  result per frame, lane_source last).
- Summary json `<out>/summary.json`: per episode frames, frames with >= 1 lane, frames with an ego pair (use
  `scripts/phone/lead_ext_replay.py ego_lane`), per scenario fractions.
- `--overlay N`: write N random frames with lanes drawn (ego pair coloured) to `<out>/overlay/` for visual QC.

## 2. geo_hold_lanes_replay.py — Python mirror of the app's lead=geo_hold path WITH lanes
- Read `apps/android/app/src/proto/java/com/fa26ai71/adas/proto/AdasPipeline.kt` (lead path, geo_hold branch ~L690-720),
  `LeadSelector.kt`, `LeadHold.kt`, and the existing mirrors `scripts/phone/geo_hold_replay.py` (ego == null case) and
  `scripts/phone/lead_ext_replay.py` (ego polygon, `ego_lane`, `select`, LeadHold with ego). Mirror the app exactly: when the
  frame's lane result has an ego pair -> LeadSelector.select with the ego polygon (+ LeadHold with ego as the app does); when it has
  none -> GeoCorridor + LeadHold exactly as geo_hold_replay.py. Cite Kotlin file:line for every rule in the docstring.
- CLI: `--runs DIR` (run folders T_<id> with tracks.csv/headless.json/run.json, e.g. `E:/week_runs/a53v2b/cam_in` or `fused_in`),
  `--lanes DIR` (`<lanes>/<ep>/lanes.csv|metrics.csv`; map run T_<safe> -> episode by the same `re.sub(r"[^0-9A-Za-z]", "x", ep)`),
  `--out DIR`, `--w 1280 --h 720 --cx 640 --cy 326.5 --cam-h 1.5`. Output: copy of each run folder with tracks.csv `is_lead`
  replaced (everything else byte-identical), plus `<out>/lead_summary.json` (frames with lane ego lead vs geo fallback lead).
- Parity tests: (a) with an empty lanes dir the output is_lead equals geo_hold_replay.py output on a synthetic run; (b) synthetic
  frame with an ego pair and two tracks (one inside the polygon, one outside but inside the GeoCorridor) -> the inside one is lead;
  (c) LeadHold release when the held track leaves the ego polygon (as the Kotlin rule).

## 3. Verify (do not run the full capture)
`python -m pytest tests/carla tests/phone -q` all green (report counts); run carla_lanes_clrnet on 2 episodes
(`ONC_PASS_Town01_*` first one and `CCFhos_Town01_gna_e20_o30_car_ClearNoon`) with `--overlay 10` to `E:/week_runs/a54/smoke` and
report ego-pair fraction per episode + paths of overlays; run geo_hold_lanes_replay on those 2 runs and report how many lead
frames come from the ego polygon. Reply with diff summary + pytest output + smoke numbers.
