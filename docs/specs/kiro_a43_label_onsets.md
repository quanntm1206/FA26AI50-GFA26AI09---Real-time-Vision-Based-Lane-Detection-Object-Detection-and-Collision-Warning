# Kiro spec — amendment 43 / tier 2: onset clips + label sheet for hand labelling (IVBSS definition)

Create `scripts/phone/a73_label_onsets.py` and `tests/phone/test_a73_label_onsets.py`. Nothing else; do not commit.

## Input
- `--variant NAME=RUNSDIR` (repeatable): folders of run folders with `tracks.csv` (phone runs `T_<id>` or replay outputs of
  `warn_rules_replay.py`, folder names may carry prefixes/suffixes like `base_T_<id>_S6v10r0`). Segment id = the
  `\d{8}_\d{6}` part of the run folder name.
- `--video-root DIR` (default `E:/A73_raw/drive_20261004/raw/Movies/LaneTeach`): video = `LaneTeach_<id>.mp4`.
- `--ego-dir DIR` (default `E:/week_runs/ego`): `a73_<id>.csv` (video_ms, speed_mps, along_mps2).
- `--out DIR`, `--segments id1,id2,...` (optional filter), `--pre 5 --post 5` seconds.

## Onsets
Per variant and run: lead rows (`is_lead == 1`), per video_ms take the max `level`; onset = 0 -> >= 1 between consecutive
video_ms of the run. Then build the UNION over variants: onsets of different variants within 1.0 s of each other in the same
segment are the same onset (one row, one clip); columns `in_<variant>` = 1/0 say which variants fired it.

## Outputs
1. `OUT/clips/<onset_id>.mp4`: [t - pre, t + post] of the segment video, scaled to 960 px wide, H.264, with an overlay drawn
   with OpenCV on every frame: the lead box of the nearest tracks.csv row (any variant that fired, else the first variant),
   text `t=<s> v=<km/h> TTC=<s> lvl=<level>` and a red border during the frames where the level >= 1. Video time ↔ tracks
   video_ms is 1:1 (same file the phone played).
2. `OUT/labels.csv`: `onset_id, segment, t_s, speed_kmh, imu_min_along_3s, imu_brake_2ms2, in_<variant>..., clip,
   label, threat_developed, note` — `label` / `threat_developed` / `note` empty for the owner. imu columns from the ego csv
   over [t, t+3] s (`imu_brake_2ms2` = 1 if min along <= -2.0).
3. `OUT/README.md`: how to label, with the IVBSS definition verbatim from docs/reports/app/app_fps_protocol_v1.json
   amendment_37 tier2_protocol.label, and the allowed values: label ∈ {valid, invalid, unsure}, threat_developed ∈ {y, n}.
4. `OUT/sample20.csv`: a deterministic 20 % sample of onset_ids (seed 17) for the re-label pass.

## Tests (synthetic: tiny tracks.csv + a 3 s synthetic mp4 written with cv2 in tmp_path)
- onset detection 0->1 only; union merges onsets 0.5 s apart from two variants, keeps 2.0 s apart separate.
- clip length ≈ pre+post (clamped at video start/end), overlay does not crash when no box.
- labels.csv columns exactly as listed; imu_brake flag from a synthetic ego csv.
Run `wsl /home/admin_mugen/adas_exp/.venv/bin/python -m pytest tests/phone/test_a73_label_onsets.py -q` from /mnt/e/wt_app_test.

Reply with the diff summary and pytest output.
