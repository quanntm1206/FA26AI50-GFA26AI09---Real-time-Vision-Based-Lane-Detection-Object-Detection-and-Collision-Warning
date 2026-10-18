# DATA REQUEST — SoftRain / Fog FCW pack (G-WX_rain_fog)

## Why blocked
Local SoftRain dirs under `D:\adas_rtx4060\in_mirror\*soft_rain*` are **roadline-depth** captures (`quan-carla-roadline-depth-dynamic-v2`) with `capture_report.json` only — **not** FCW crash episodes. RGB filenames referenced in reports were not found on D: or G:/ADAS.

WetCloudyNoon FCW optional pack already establishes met proxy. SoftRain/Fog needed for rain/fog claim.

## Accept criteria
1. FCW-style episodes with `frames.jsonl` (same schema as `optional/capture_fcw_v2` / crash_v2 pass2).
2. Weather tag in {SoftRain*, HardRain*, Foggy*} and `weather_adverse=true` preferred.
3. Matching `runtime_*` parallel outputs OR raw frames sufficient to run A1/A2/A4 sensitivity.
4. Place under e.g. `D:\adas_rtx4060\ttc_proof\data\crash_v2_20261016\optional\capture_fcw_softrain_fog\`.

## After drop
```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File `
  "D:\wt_ttc_proof\docs\reports\Task2_Report_charts\ch5_assets\t3_ttc_proof\scripts\try_unblock_when_ready.ps1"
```

Dry-run status: `scripts/try_unblock_when_ready.ps1` writes `results/rie_v2/stretch_dry_run_v1.json`.


Full capture SPEC: PROTOCOL_NOTE_SOFTAIN_FCW_CAPTURE_SPEC_v1.md


After drop: `python docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/scripts/run_next_all_tracks_gates.py`


Search 2026-10-18: NEVER_CAPTURED_AS_FCW - see results/rie_v2/t0_data_find_report_v1.json (capture_fcw_v2 has ClearNoon+WetCloudyNoon only).

