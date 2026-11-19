# Phone prototype — UPDATE 2026-11-20 (read first; the 2026-11-10 text below is history)

- **APK** (models inside, not in git): Google Drive `ADAS/apk/adastest_F17_default_b1a4c06.apk` + `.sha256.json` (sha256 `ae19c95c…43f6`, app/exp-test-20261110 @ b1a4c06). Install: `adb install -r <apk>` (package `com.fa26ai71.adastest`; if the phone has a build signed on another PC: back up `/sdcard/Android/data/com.fa26ai71.adastest/files/AdasTest`, uninstall, install).
- **Interactive default F17**: detector **D-d** `544x960_fp16_dd` (parity r2 PASS, so the D-d note below is resolved), HUD box smoothing on, lane student on HTP + LaneSmoother v2, lane spaced by speed, thermal app_v9. Rollback: `AppDefaults.DET_VARIANT = "544x960_fp16"`, `BOX_SMOOTH = "off"`.
- **Flags that exist but are OFF** (failed their gates, see `docs/reports/app/lane_stability_methods.md`): `lead_debounce`, `ttc_gate`, `cutin`, `lane_curve`, `lane_smooth=v3`, `lane_source`, `lane_rowfilter`, `lane_occlusion`, `lane_window`, `lane_hud_smooth`.
- **Known limits for the demo**: lead box switches about 20-26 times / min; lane on the HUD lags the lane result (p50 134 ms); no cut-in warning; warnings on the VN clip are rare (1-2 per 10 min, at a red-light stop).
- **Demo videos** (not in git): VN clip A/B F17 | F18 | CLRNet PC and KITTI 0007 old vs F17, on the build PC under `E:\week_runs\demo_ab` with README; live-road demo not done yet.
- **Amendment 6 (2026-11-20, night)** — results in `docs/reports/app/lane_stability_methods.md`:
  - `lane_vp` / `lane_virtual` (vanishing point filter, virtual ego lane) exist but are OFF: G3 0.874 -> 0.750 and OV gates failed (the filter also drops real ego lanes in the city).
  - **Setup screen "Setup lane ảo"** (button on the proto main screen, `CalibrationActivity`): Start -> (1) drive straight ~10 s (horizon / vanishing point), (2) left wheel on the left marking 3 s, (3) right wheel on the right marking 3 s -> Save (Retry / Reset available). Stored in SharedPreferences, logged in run.json (`vl_cal`), override for headless runs with the `vl_cal` extra. Only used when `lane_virtual=on`. Not yet tested on a real road.
  - **TTC**: the interactive default is still range=app, ttc=app (KITTI dev TTC MAE 12.7 s, FCW F1 0.08). Candidate F23 = range `v2m` + ttc `ekf_h` + `ttc_gate=on40` (448a51a): KITTI dev F1 0.64, 1.55 false warnings/min, MAE 0.44 s; VN clip 1 false warning onset per 10 min (offline / replay). Not the default yet: waits for one on-device confirm run with 448a51a and the owner's decision. Headless: `run_config` range=v2m ttc=ekf_h + fps extra `ttc_gate=on40`.
  - Videos (not in git): `E:\week_runs\demo_ab\ab_kitti_0007_f23.mp4`, `ab_vn_f23.mp4`, `ab_vn_vp_a6.mp4`.# Phone prototype 2026-11-10 — object side, ready for the depth work (read this first)

Branch: `app/feat-phone-proto-20261110` (from `app/exp-e5-phone-bench`). Purpose: an Android prototype on the **Samsung Galaxy A73**
(`AdasProto`, flavor `proto`) that the depth/range work can build on. The object detector is already chosen, measured and wired;
this file tells another agent how to rebuild the app on another machine and where the object outputs are for depth.
Full evidence: `docs/reports/object/FA26AI71_Object_Report.md` (§10–§11), `docs/reports/e5/E5_report.md`,
`docs/reports/e5/phone_fps_v1.json`. Repo branch map: `docs/BRANCHES.md`.

## 1. Object model used by this prototype
| Item | Value |
|---|---|
| Default detector | **E5 yolo11n, run D-b**, TFLite fp16, input 544x960 (letterbox, NHWC float32 RGB/255, pad 114), file `yolo11n_e5_544x960_fp16.tflite` (sha256 `24538cf7…`) |
| Runtime | LiteRT 1.4.2 classic `Interpreter` + `GpuDelegate` "tuned" (precision loss allowed, sustained speed, serialization cache in `filesDir/gpu_cache`) |
| Classes | 10 BDD100K ids (pedestrian, rider, car, truck, bus, train, motorcycle, bicycle, traffic light, traffic sign); the E5 models were trained on the 7 safety classes [0,1,2,3,4,6,7] |
| Quality | BDD val mAP50 (7 classes) 0.5747 at 544x960 (gate G1 ≥ 0.5673); phone vs PC parity: mAP diff 0.0034, 99.45 % boxes matched |
| Speed on the A73 | 74.6 ms per image (bench, pre + infer + post); 9.6 FPS over a 10-min clip with the object path only and the app thermal caps lifted |
| Alternative | `544x960_fp16_dd` = **run D-d** (BDD + 298 human-labelled A73 frames): +0.074 AP7 over D-b on held-out A73 fold B, level with YOLOv8s. Same architecture and speed. **Phone parity for D-d has not been run yet** — run `push_bench.ps1 -Stage parity -ParityVariant 544x960_fp16_dd` before relying on it. |
| Fallback | if the TFLite model cannot be opened, the app logs a warning and uses the old deployed `yolov8s_a73_320_int8conv.onnx` (onnxruntime-android) |

Rejected on purpose (do not switch to them for quality): smaller inputs 448x800 / 384x672 / 320x576 (much faster, but mAP50 0.544 / 0.505 /
0.454 < G1); int8 on the GPU delegate (fails phone parity, mAP50 0.523 vs 0.580 on PC). int8 on the CPU passes parity but is 194 ms.

Code: `apps/android/app/src/proto/java/com/fa26ai71/adas/proto/TfliteYoloDetector.kt` (detector), `YoloDecode.kt` (letterbox, decode, NMS),
`YoloDetector.kt` (`ObjectDetector` interface), `ProtoActivity.kt` (`PROTO_DET_VARIANT`, `openHeadlessDetector`), `BenchExtras.kt`/`BenchRunner.kt` (bench).

## 2. Rebuild on another machine
1. Checkout: `git fetch origin && git switch app/feat-phone-proto-20261110`.
2. **Models are not in git** (weights, size, BDD100K non-commercial research licence). Download the folder
   **Google Drive `ADAS/data/packages/phone_proto_20261110/models/`** (12 files, ~404 MB), then
   `python scripts/phone/install_proto_models.py --from <downloaded models folder>` — it copies each file to its asset folder and
   checks sha256 against `apps/android/MODELS_SHA256.json` (exit 1 on any missing file or mismatch).
3. Android SDK: create `apps/android/local.properties` with `sdk.dir=<your Android SDK path>` (gitignored). JDK 17. AGP 8.7.3, Kotlin 2.0.21,
   Gradle 8.9 wrapper, compileSdk 35, minSdk 29, arm64-v8a. Do **not** bump LiteRT to 2.x: it ships Kotlin 2.4 metadata that Kotlin 2.0.21 cannot read.
4. Build + unit tests: `cd apps/android && ./gradlew :app:testProtoDebugUnitTest :app:testMarkingDebugUnitTest :app:assembleProtoDebug`
   (expected on 2026-11-10: 165 + 63 tests, 0 failures).
5. Install: `adb install -r app/build/outputs/apk/proto/debug/app-proto-debug.apk` (package `com.fa26ai71.adasproto`).

## 3. Run
- Interactive: open **AdasProto** → Camera / Video / Stream. The detector is the default above (logged as `detector_backend` in each run's `run.json`).
- Headless video replay (no driving needed) — push an own clip into the app, then:
  ```
  adb push clip.mp4 /data/local/tmp/clip.mp4
  adb shell run-as com.fa26ai71.adasproto sh -c 'mkdir -p files/clips && cp /data/local/tmp/clip.mp4 files/clips/clip.mp4'
  adb shell am start -S -n com.fa26ai71.adasproto/com.fa26ai71.adas.proto.ProtoActivity \
     --es video clips/clip.mp4 --ei duration_s 600 --es thermal_policy app --es lane on \
     [--es det_model yolo11n_tflite_544x960 --es det_variant 544x960_fp16_dd --es det_backend gpu --es gpu_opts tuned]
  ```
  Logs land in `/sdcard/Android/data/com.fa26ai71.adasproto/files/AdasProto/<stamp>/` (`run.json`, `metrics.csv` per processed frame:
  `det_ms`, `lane_ms`, `total_ms`, `range_m`, warning state; `events.csv`; `thermal.csv`; `headless.json` + `DONE` at the end).
  `thermal_policy uncapped` lifts the app FPS caps for measurement only (SEVERE pause and the 45 °C stop stay). `lane off` = object path only.
- Scripted: `pwsh scripts/phone/push_bench.ps1 -Stage stream|grid|parity|cleanup` (edit the SDK/adb path at the top), screen-recorded demos:
  `pwsh scripts/phone/record_demo.ps1` (`screenrecord --size 1600x720`; the A73 encoder fails at native 2400x1080).

## 4. What the depth work gets from the object side
- Per frame: `YoloResult.boxes` (`DetBox`: x1, y1, x2, y2 in source pixels, score, classId, className) from `ObjectDetector.detect(...)`,
  then `AdasPipeline.process(...)` → tracks, vehicle type (car/truck crops ≥ 48 px, `vt_car_224.onnx` / `vt_truck_224.onnx`), range from box
  height with `RangeSizePrior` (`size_prior_v1.json`), lead selection, TTC / safe-gap state. This is the place to plug a depth cue.
- PC-side contract for the same data: `Phân chia/Integration_Triet_Khang/contracts/` (`track_frame_v1`), runtime
  `Phân chia/Integration_Triet_Khang/runtime/parallel_perception.py`.
- Known limits: with lane on, CLRNet (≈ 485 ms per lane frame, serial) holds the whole app at 3.6–4.8 FPS — a lane task is open
  (`docs/reports/e5/PROMPT_lane_session_plan.md` is local only; ask the owner). The app `ThermalPolicy.kt` caps 8 FPS (3 at MODERATE).
  All phone numbers are from one A73 and one own clip; phone camera calibration is deferred (range numbers on A73 are qualitative).

## 5. Rules for the agent
- Do not commit model files, APKs, dataset images or clips. Do not change `protocol/*.json`, `contracts/*`, `src/adas_baselines/contracts.py`, `pipeline.py`.
- Do not use BDD100K test, CULane test or the sealed/embargo sets. Keep screenshots and screen recordings of demo runs with a README.
- Use `git -C <path>`; no force push; never push `main`.
