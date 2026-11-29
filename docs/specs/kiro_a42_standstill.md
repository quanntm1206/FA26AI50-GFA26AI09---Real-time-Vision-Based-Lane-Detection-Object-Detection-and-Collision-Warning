# Kiro spec — amendment 42: S6 standstill onset suppression + comma2k19 ego input

Files: modify `scripts/phone/warn_rules_replay.py`, `scripts/phone/ego_signals.py`, `tests/phone/test_warn_suppress.py`,
`tests/phone/test_ego_signals.py`. Nothing else; do not commit. No flag ⇒ output byte-identical (keep that test green).

## S6 in warn_rules_replay.py (same machinery as S2–S5: lead rows, after gate_lead, `--suppress` string)
`S6:v_stop_kmh=V,rep_s=R`
- Applies only on lead rows where ego speed_mps*3.6 < V (NaN speed → no suppression).
- R == 0: block every NEW onset there (previous lead row of that track at level 0 → stay 0). Ongoing warnings are not cut.
- R > 0: block a NEW onset there only if ANY lead onset (any track, after suppression) happened in the last R seconds
  (scene-level memory, because track ids change at standstill). The first onset is allowed.
- Folder suffix like the others, e.g. `_S6v5r10`.

## Ego mapping for comma2k19 runs
`ego_csv_path`: a run whose name or headless video contains `c<3 digits>` (e.g. `pcD1ekfh_c051`, video `c051.mp4`) →
`DIR/comma_c051.csv`. Keep KITTI / A73 rules first, unchanged.

## ego_signals.py: new subcommand `comma`
`python scripts/phone/ego_signals.py comma --seg DIR --name c051 [--seg ... --name ...] --out OUTDIR` → `OUTDIR/comma_<name>.csv`
columns `video_ms,speed_mps,along_mps2,along_src` at 10 Hz: speed from `processed_log/CAN/speed/{t,value}` with t relative to
`global_pose/frame_times[0]`; sort by t, drop samples whose dt <= 1e-4 s, interpolate on a 0.1 s grid, 0.5 s moving mean,
along = gradient; along_src = "can". Also accept `--index FILE` (lines `c001 <segdir>`) instead of repeated --seg/--name.

## Tests
- S6 R=0: ego 2 km/h, onset blocked; ego 30 km/h kept; ongoing warning that started at 30 km/h and continues below V kept.
- S6 R=10: two onsets 3 s apart at standstill on different track ids → first kept, second blocked; 12 s apart → both kept.
- comma ego: synthetic t with a duplicate timestamp → finite along everywhere; grid 10 Hz.
- ego_csv_path maps `pcD1ekfh_c051` → `comma_c051.csv`.
Run `wsl /home/admin_mugen/adas_exp/.venv/bin/python -m pytest tests/phone/test_warn_suppress.py tests/phone/test_ego_signals.py tests/phone/test_warn_rules_replay.py -q` (from /mnt/e/wt_app_test): all green.

Reply with the diff summary and the pytest output.
