# Design — TTC proof post-capture CF merge + SoftRain met (2026-10-18)

## Question
After CARLA gather (ped RGB regen + SoftRain/Fog FCW pack): does reinfer open CF@1.2 under deploy **A22**, and does SoftRain met A4≥A1/A2 sign-hold?

## Constraints
- Deploy lock: A22 @ reaction_s=1.2 / brake=1.0
- No protocol/contracts edits; no hyperparameter changes
- SoftRain Deferred until runtime met-eval
- CARLA media: previews+video → Drive (option A confirmed)

## Method
1. **N0 media:** preview JPG + MP4 per episode; Drive `G:\My Drive\ADAS\results\ttc_proof_carla_media\<run_id>\`
2. **N1:** Overlay yolov10s reinfer peds into sealed track_frames for ep006/014/015; CF@1.2 under A22
3. **N1b:** Partial-overlay sandwich vs A22 on ped14; hwy/FA identity
4. **N2:** `parallel_perception` + `khang.fusion_hook` → `runtime_fcw_softrain_fog`; mirror WetCloudy sensitivity JSON
5. **N3:** Train only if N1 fails all three (skipped)

## Results
- N1: PASS_PARTIAL — ep014/015 CF-open; ep006 no A22 warn
- N1b: PASS_DEPLOYABLE — ped14 13/14 (help=2, hurt=0); hwy/FA identity
- N2: Established — overall_sign_holds + grid_all on SoftRainNoon/Sunset, HardRainNoon, FoggyNoon
- N3: skipped

## Artifacts
- `results/rie_v2/ped_reinfer_cf_merge_v1.json`
- `results/rie_v2/a22_reinfer_holdout_sandwich_v1.json`
- `results/rie_v2/sensitivity_met_softrain_v1.json`
- `results/rie_v2/carla_media_upload_latest.json`
- scripts: `run_ped_reinfer_cf_merge_v1.py`, `run_a22_reinfer_sandwich_v1.py`, `run_softrain_runtime_met_v1.py`

## Strength
Moderate (regen corpus + optional SoftRain pack; SoftRain cells saturated at n=2/weather). Deploy remains A22@1.2.