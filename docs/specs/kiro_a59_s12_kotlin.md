# Kiro spec — amendment 59 step 7: S12 (OSM divided-road onset gate) in the app, default OFF

Read `docs/reports/app/app_fps_protocol_v1.json` -> `amendment_59` (`S12_osm_divided`, `result_loso_pre`) and the Python
reference: `scripts/phone/osm_divided.py` (map-matching, divided flag) and the S12 suppressor in
`scripts/phone/warn_rules_replay.py` (closing_1s > v_ego + m, |v_lat_1s| < 0.5, block NEW onset, re-fire). Mirror how S9 was
ported: `apps/android/app/src/proto/java/com/fa26ai71/adas/proto/S9Gate.kt`, `OnlineCalib.kt`, `RunConfig.kt`
(`onset_gate`), `AdasPipeline.kt`, `TracksCsv.kt`, tests `S9GateTest`, `S9ParityTest` (+ `scripts/phone/s9_parity_fixture.py`).
Another Kiro job is running a phone bench and has uncommitted edits in `BenchActivity.kt`, `OpBenchPlan.kt`, `OpModelBench.kt`,
`OpBenchPlanTest.kt` — do NOT edit those files. Do not run adb (the phone is busy). Do not commit.

## 1. Offline road table asset
`scripts/phone/osm_road_asset.py`: from `E:/week_runs/a59/osm_area.json` write a compact asset of the ways relevant to S12
(all highway ways in the bbox with oneway flag + the precomputed `divided` flag per way exactly as osm_divided.py decides it)
as polylines in a local ENU frame (origin = bbox centre, metres, float32) -> `apps/android/app/src/proto/assets/osm_divided_hcm.bin`
(+ a small JSON header: origin lat/lon, way count, version, sha256). Keep it small (report bytes); the asset is generated,
add it to .gitignore if > 2 MB and document the regeneration command.

## 2. Kotlin
- `OsmRoadIndex.kt`: loads the asset, grid index, `match(lat, lon, bearingDeg, speedMps) -> (wayId, divided, distM)` with the
  same rules as osm_divided.py (<= 15 m, heading < 30 deg respecting oneway, keep previous match when bearing missing or
  speed < 2 m/s).
- `S12Gate.kt`: same lifecycle as S9Gate; uses the per-track 1 s range slope (closing), ego speed, calibrated lateral slope
  (OnlineCalib as S9) and the current road match; blocks a NEW lead onset when divided AND closing > v_ego + m (m = 2) AND
  |v_lat| < 0.5 m/s.
- GPS source in the app: the same GPS input the app already uses for ego speed (run config `gps_csv` for replay runs and the
  live location provider if present — read the code; if the app has no live GPS path, S12 works only with `gps_csv` and
  that is documented).
- `RunConfig.onsetGate` gains `"s12"` (and `"s9,s12"` not needed); default stays `"off"`; `TracksCsv` logs the blocked flag
  like S9.
- Tests: `OsmRoadIndexTest` (synthetic dual carriageway vs two-way road, noisy GPS), `S12GateTest` (block / no block /
  re-fire / not divided), `S12ParityTest` with a Python-generated fixture (`scripts/phone/s12_parity_fixture.py`) from real
  group-T runs: the Kotlin gate must reproduce the Python S12 decisions on >= 99 % of onset decisions (report exact).
- `./gradlew --offline :app:testProtoDebugUnitTest :app:assembleAdastestDebug` green.

## 3. Phone plan (do NOT run now)
Write `scripts/phone/abba_s12.ps1` that runs, on battery with the usual gates (thermal 0 and battery >= 25 % at each start),
an ABBA on one 20-min test clip (`E:/week_runs/t_segments.txt` 092055 — divided fraction 0.99) with `onset_gate=off` (A) and
`onset_gate=s12` (B) + its gps_csv, pulling each run like `run_app_test_queue.ps1`. Then a parity check script comparing the
B run's blocked onsets with the Python replay of the same run.

Reply with diff summary, asset size + sha, test counts, parity %, and the exact command to run the ABBA later.
