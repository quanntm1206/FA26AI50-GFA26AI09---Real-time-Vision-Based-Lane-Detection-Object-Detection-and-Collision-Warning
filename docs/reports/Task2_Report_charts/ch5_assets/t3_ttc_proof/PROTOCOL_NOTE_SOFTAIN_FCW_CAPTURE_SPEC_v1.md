# PROTOCOL_NOTE — SoftRain/Fog FCW capture SPEC v1

Updated: 2026-10-18
Status: **SPEC ONLY** — no CARLA run in this phase. Claim remains **Deferred**.

## Goal
Produce FCW-compatible SoftRain*/HardRain*/Foggy* episodes with `frames.jsonl` matching optional FCW layout (not roadline SoftRain mirrors).

## Accept schema
- Same fields as `optional/capture_fcw_v2` / pass2 `frames.jsonl`: episode, frame_id, t_s, gt_gap_m, weather, weather_adverse, scenario, phase, speeds.
- Matching `runtime_*` parallel outputs (`track_frames`, `track_range_risk`, corridor) OR raw frames sufficient to re-run parallel pipeline.
- Place under: `D:\adas_rtx4060\ttc_proof\data\crash_v2_20261016\optional\capture_fcw_softrain_fog\`

## Non-goals
- Using `in_mirror/*soft_rain*` roadline reports as FCW evidence
- Claiming SoftRain sensitivity Established without frames

## After drop
`scripts/try_unblock_when_ready.ps1` → `stretch_dry_run_v1.json` ready=true → met sensitivity mirroring WetCloudyNoon.
