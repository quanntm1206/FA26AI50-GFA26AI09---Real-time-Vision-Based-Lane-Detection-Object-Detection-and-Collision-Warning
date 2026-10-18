# DATA REQUEST — Ped RGB for re-infer (G-PED ep006/014/015)

## Why blocked
- First person det is already too late for CF at reaction_s=1.2 (see `ped_cf_fail_hardblock_proof.json`).
- Conf threshold down to 0.01 does not move first det earlier.
- Pre-person detections are traffic sign/car only (miscls hypothesis rejected, v9).
- `pass2/.../frames.jsonl` references `frames/<episode>/*.jpg` but **frames/ directory is absent** on disk — cannot re-infer.

## Accept criteria
Provide RGB for at least:
- `ep006_PED_ClearNoon_30kmh_0011`
- `ep014_PED_ClearNoon_50kmh_0011`
- `ep015_PED_ClearNight_50kmh_0011`

Layout example:
`D:\adas_rtx4060\ttc_proof\data\crash_v2_20261016\pass2\crash_test_ped_v1_p2_sys_b1.0\frames\<episode>\000000.jpg`

## After drop
`try_unblock_when_ready.ps1` will re-infer with existing yolov10s weights at low conf and report whether first-person time moves enough for CF under locked reaction_s=1.2.

Dry-run status: `scripts/try_unblock_when_ready.ps1` writes `results/rie_v2/stretch_dry_run_v1.json`.


Full re-infer/train SPEC: PROTOCOL_NOTE_PED_EARLIER_DET_SPEC_v1.md


After drop: `python docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/scripts/run_next_all_tracks_gates.py`


Search 2026-10-18: NOT downloadable - see results/rie_v2/t0_data_find_report_v1.json (JPEG never uploaded; original hosts gone).

