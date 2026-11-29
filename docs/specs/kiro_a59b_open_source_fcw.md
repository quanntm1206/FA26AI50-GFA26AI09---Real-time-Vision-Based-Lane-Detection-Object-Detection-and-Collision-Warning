# Kiro spec — amendment 59b: open-adas and flowpilot FCW on the same data

Read `docs/reports/app/app_fps_protocol_v1.json` -> `amendment_59.addendum_59b_more_open_source` and `amendment_58`
(`openpilot_code_facts`, `result_openpilot`) first. Do not commit. D: read only. Do not touch `apps/android` or
`scripts/phone/warn_rules_replay.py` (other jobs). Third-party code goes to `E:/ext/<name>` (read only after download);
our code under `scripts/ext_fcw/` + `tests/ext_fcw/`; outputs under `E:/week_runs/a59b/`. The owner approved downloading these
two projects and the model files their official README links to. Check each download's size before fetching; record URL,
license, commit sha, sha256 of model files.

## 1. open-adas (vietanhdev/open-adas, MIT)
- Shallow clone the default branch. Read the FCW path end to end (object detector CenterNet -> distance via the bird's-eye /
  camera model -> collision warning decision; config thresholds) and cite file:line for every rule.
- Models: download from the README's linked archive (record URL + size). If the detector ONNX needs a custom op (e.g. DCN /
  ctdet plugin) that ONNX Runtime cannot run, try the repo's exported ONNX without the plugin; if impossible, report "not run"
  with the exact reason and stop this system.
- Port to `scripts/ext_fcw/open_adas_fcw.py`: their preprocessing, detector decode, distance model (re-derive the camera model
  for A73: fx = fy = 1278.3, principal point (960, 540), height / pitch from `E:/week_runs/a58/calib_a73_t11.json`; for
  comma2k19 use the camera of amendment 58's runner), their warning rule exactly; ego speed from `E:/week_runs/ego/a73_<seg>.csv`
  (comma2k19: the c2k ego csvs) if the rule uses it. Output per run: onsets.csv (t_s, track/box, distance, reason).
- Tests: rule logic on synthetic tracks; camera-model distance on a synthetic box.

## 2. flowpilot (flowdriveai/flowpilot, GPL-3.0)
- Shallow clone (repo ~950 MB with history — use `--depth 1` and git-lfs include only the driving model files). Read where
  FCW is raised (events / planner / model meta) and whether it needs the system engaged; cite file:line.
- If the disengaged FCW is model-based: adapt the amendment 58 runner (`scripts/oprun/`) to flowpilot's model inputs/outputs
  and thresholds (new module `scripts/ext_fcw/flowpilot_run.py`; do not modify scripts/oprun). If it only exists when
  engaged: report that, and ALSO report its model's lead outputs on comma2k19 vs radar as a port check.

## 3. Run + labels
- Run both systems on the 11 A73 test segments (videos `E:/A73_raw/drive_20261004/raw/Movies/LaneTeach/LaneTeach_<seg>.mp4`,
  segments as in `E:/week_runs/a58/t11/runs`) and on comma2k19 (188 segments, as `E:/week_runs/c2k`).
- comma2k19: radar-false/h and hard-brake recall with the amendment 42/44 scoring.
- A73: match onsets to `E:/week_runs/label_t11/label_F.csv` (same segment, |dt| <= 1.0 s); unmatched onsets -> blind clips
  with `scripts/phone/a73_label_onsets.py` style into `E:/week_runs/label_a59b/` (system names hidden) + `unlabelled.csv`.
- Summary `E:/week_runs/a59b/summary.json` per system: onsets, matched invalid / valid-threat, unlabelled, comma2k19 numbers.

Reply with diff summary, pytest counts, download records (URL, size, sha), the FCW code facts with file:line, run counts,
unlabelled counts, and any system not run with the reason.
