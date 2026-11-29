# Kiro spec — amendment 49: port S9 (oncoming-left onset gate) + online camera calibration to the app, default OFF

Repo E:\wt_app_test, Android app `apps/android/app/src/proto/java/com/fa26ai71/adas/proto/`. Do not commit. Do not change any default.

## Reference (Python, the spec of truth)
- S9 in `scripts/phone/warn_rules_replay.py` (search `S9`): per track keep rows of the last 1.0 s (t, range_m, X); at a lead row that
  would be a NEW onset (previous lead row of that track had level 0, this one >= 1): closing = -(least-squares slope of range vs t,
  >= 3 rows), Xmed = median X (>= 3 rows), ego speed v; block (level 0) if closing > v + m AND Xmed < -hw. m = 9.0, hw = 1.0.
- X = (u - cx) * H / (y2 - v0), u = box bottom-centre x, y2 = box bottom y, in source frame pixels; skip when y2 <= v0 + 2.
- Calibration method: `E:/week_runs/a47_path.py` function `calib` (horizon v0 = median vanishing-point y of the lane rows, cx = median
  vanishing-point x, H = 3.5 * (v - v0) / W_px with W_px = median width of the ego lane pair at row v = 0.85 of the lane crop, using
  widths in the 10–90 % band).

## App changes
1. New `S9Gate.kt` (pure Kotlin, no Android deps): `class S9Gate(m: Double = 9.0, hw: Double = 1.0, winS: Double = 1.0, minRows: Int = 3)`
   with `fun observe(trackId: Int, tS: Double, rangeM: Double?, xM: Double?)` (call for every track every frame) and
   `fun blockOnset(trackId: Int, tS: Double, egoMps: Double?): Boolean`, plus pruning of tracks not seen for > winS.
2. New `OnlineCalib.kt`: accumulates vanishing points and ego-pair widths from the lane results the pipeline already has; exposes
   `cx`, `v0`, `camH` (null until >= 200 lane frames with an ego pair; median-based, 10–90 % band like the Python); falls back to the
   current defaults (frame centre, yHorizonFrac * h, leadCamH) when null.
3. `RunConfig` / headless extras: new key `onset_gate` with values `off` (default) | `s9`. Only when `s9`: the pipeline feeds
   S9Gate.observe with every track and, at the lead's new onset, applies blockOnset with the fused ego speed (the same source
   `on40e` uses); a blocked onset keeps level 0 for that frame (exactly like the Python mirror). Everything else unchanged.
4. Log a new tracks.csv-compatible signal only if needed by parity: no new columns unless required; prefer an extra `events.csv` line
   `S9_BLOCK` with track id, closing, Xmed.

## Tests (`apps/android/app/src/testProto/java/com/fa26ai71/adas/proto/S9GateTest.kt`, `OnlineCalibTest.kt`)
Mirror the Python cases of `tests/phone/test_warn_suppress.py` S9 tests (oncoming left blocked; right side kept; same-direction kept;
< 3 rows kept; NaN ego kept) with the same numbers, and calibration on synthetic lanes (known vp and width → known cx, v0, H).
Default-off test: with `onset_gate` absent the pipeline config is identical to before (extend `AppDefaultsTest` if appropriate).

## Verify
Run the unit tests the repo uses for the proto flavour (find the gradle task in `apps/android` — e.g. `testProtoDebugUnitTest` or
`testAdastestDebugUnitTest`; use the existing wrapper `apps/android/gradlew.bat`). All tests must pass. Reply with the diff summary,
the gradle task you ran and its summary line (tests / failures).
