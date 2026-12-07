# Built-in demo scenarios (app 0.5.2)

Ten A73 drive windows ship inside the APK (`apps/android/app/src/proto/assets/scenarios/`). In the app: **ON-DEVICE ADAS – VIDEO REPLAY**,
then pick a `▶ NN  Title` row. The clip is copied out of the APK once (`ScenarioCatalog.clipFile`), its GPS CSV is loaded with it, and the full
pipeline (detector, lane, tracking, range / TTC, S12 map gate, alerts) runs on every frame; the HUD shows `GPS` speed instead of `SIM`.

| ID | Title | Source drive, window | Why chosen (owner label) |
|---|---|---|---|
| 01 | Following a slowing truck | 20261004_090054, 30–70 s | t=49.22 valid: truck slows to cut across |
| 02 | Truck across the median | 20261004_090054, 0–35 s | t=4.898 invalid: truck on the other side of the median (S12) |
| 03 | Motorbike crossing at a crosswalk | 20261004_090054, 410–450 s | t=429.58 / 431.52 invalid: motorbike crossing |
| 04 | Bus overtaking on the right | 20261004_090054, 250–290 s | t=265.72 / 273.72 invalid: bus / motorbike at the right edge |
| 05 | Tanker alongside in the left lane | 20261004_090054, 700–740 s | t=721.01 invalid: tanker running alongside |
| 06 | Intersection with crossing traffic | 20261004_094055, 0–30 s | t=12.729 invalid: vehicle turning across at a junction |
| 07 | Ego lane change | 20261004_094055, 25–60 s | t=36.923 invalid: ego moved to a new lane |
| 08 | Stopped at a busy intersection | 20261004_105903, 430–470 s | t=448.21 invalid: ego fully stopped |
| 09 | Narrow road with a close lead | 20261004_105903, 170–210 s | t=186.97 / 188.27 valid: narrow road, warning reasonable |
| 10 | Vehicle approaching from behind | 20261004_120654, 565–605 s | t=583.04 unsure: vehicle coming up from behind |

Rebuild: `python scripts/demo/build_scenarios.py --raw "<Drive>/ADAS/FA26AI50_submission/datasets/5_fcw_warning/A73_raw_private" --out apps/android/app/src/proto/assets/scenarios`
(ffmpeg; H.264 1280x720 30 fps CRF 23, no audio; GPS `video_ms` shifted to clip time). Selection: `selection.csv`. Tests:
`pytest scripts/demo` and `ScenarioCatalogTest` (sha256 of every file, GPS covers each clip).
User clips in `/sdcard/Movies/AdasProto` now load `<name>_gps.csv` (or `<name>.csv`) automatically when present.

Device check 2026-12-07 (Galaxy A73, app 0.5.2): 10/10 scenarios opened, GPS loaded (31–42 rows each), no MODEL_* errors, HUD speed source
GPS. Screenshots: D:/scenario_build/screens/scenario_NN.png (not in git).
