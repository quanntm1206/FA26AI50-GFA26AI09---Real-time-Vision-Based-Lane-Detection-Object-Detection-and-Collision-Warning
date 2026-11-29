# Kiro spec — amendment 56b (EXPLORATORY): dev FCW replay with fine-tuned lane models

Read `docs/reports/app/app_fps_protocol_v1.json` -> `amendment_56` (`addendum_56b_exploratory`, `result_56a`) first. Do not
commit. Write nothing on D: (read only); outputs under `E:/week_runs/a56b/`. Reuse the 56a G3 lane chain you already ran
(`lane_replay.py infer` + `simulate` v2 with an fp32 onnx, see `E:/week_runs/a56/g3_run.ps1`).

## Inputs
- Phone runs (group T, deployed app): `E:/week_runs/tier2/T/T_20261004_{090054,094055,100056,122655}` (tracks.csv, lanes.csv,
  metrics.csv, headless.json, run.json, frames / LaneTeach input as lane_replay needs).
- Reference mirrors: `E:/week_runs/a45/ref/base_T_<seg>` (dev) and `E:/week_runs/g1/ref/base_T_20261004_122655` — their
  onsets are the labelled ones.
- Labels: `E:/week_runs/label_dev4/labels_owner_dev4.csv` + `diag_features.csv` (107 dev onsets: invalid 62, valid 45 of which
  threat 36), `E:/week_runs/label_g1/labels_owner_g1.csv` (+ its diag_features.csv; 14 fresh-dev onsets).
- Models (fp32 onnx): baseline `D:/FA26AI71_lane_student/a13_d2_export/ufldv2s800_student_a13d2.onnx`,
  `E:/week_runs/a56/ft_s17/model.onnx`, `E:/week_runs/a56/ft_s29/model.onnx`.
- A73 calibration for geo fallback: `E:/week_runs/calib_a73.json` is NOT used by the app; use the app defaults the phone runs
  used (headless.json / run.json) for the GeoCorridor fallback.

## Steps
1. **Lane chain per model per segment:** lane_replay infer + simulate (v2, as 56a) -> offline decision lanes for every phone lane
   result (matched by video_ms). Write `E:/week_runs/a56b/lanes/<model>/<seg>/lanes.csv` = the phone lanes.csv with the `lanes`
   (and vp) column replaced by the offline lanes (results without an offline item: keep phone lanes, count them), plus a copy of
   the phone metrics.csv.
2. **Lead:** `scripts/phone/geo_hold_lanes_replay.py` on a copy of the phone run with the given lanes (A73 frame 1920x1080; cx / cy /
   cam-h exactly as the app's geo_hold run config in headless.json / run.json). If geo_hold_lanes_replay cannot read the A73 run
   layout, add a small adapter flag (keep CARLA behaviour identical, test it).
3. **Parity first:** the PHONE lanes through steps 2-4 must reproduce the reference onsets of `a45/ref` / `g1/ref`
   (report onset agreement %: same lead track and |dt| <= 0.5 s). If < 95 %, stop and report why before running the models.
4. **Warnings:** `scripts/phone/warn_rules_replay.py --variants base` (exactly as the ref mirrors were produced — check
   `E:/week_runs/a45` scripts / logs for the flags) -> onsets = rising edges of the lead level.
5. **Readout per model (phone lanes, baseline fp32, s17, s29):** match each onset to a labelled onset (same segment, |dt| <= 1.0 s);
   report kept / dropped counts for invalid (by error_group a / b / other), valid-threat, valid-no-threat, on dev and fresh dev
   separately; new unlabelled onsets (count + list of segment, t_s, lead track, cls, range). Cut a 6 s clip (t-4 .. t+2 s, same
   style as `E:/week_runs/label_dev4/clips`) for each new unlabelled onset of s17 / s29 to `E:/week_runs/a56b/new_clips/` and
   write `E:/week_runs/a56b/new_onsets.csv` (onset_id, segment, t_s, clip, model list).
6. Write `E:/week_runs/a56b/summary.json` + a markdown table in the reply.

Tests: adapter flag (if added) + matching function (synthetic onsets / labels). Reply with diff summary, pytest counts, parity %,
the readout table, number of new clips, wall time.
