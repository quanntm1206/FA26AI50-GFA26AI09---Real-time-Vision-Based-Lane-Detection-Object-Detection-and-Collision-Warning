# Lane detection on phone (repo FA26AI71-vision-adas): current state and FPS bottlenecks

Base URL for sources: `https://github.com/quanntm1206/FA26AI71-vision-adas/blob/<branch>/<path>`. Abbreviations used below:
- `LFR` = [app/exp-lane-phone-fps: docs/reports/lane/LANE_FULL_REPORT.md](https://github.com/quanntm1206/FA26AI71-vision-adas/blob/app/exp-lane-phone-fps/docs/reports/lane/LANE_FULL_REPORT.md)
- `V1` = [app/exp-lane-phone-fps: docs/reports/lane/phone_lane_fps_v1.md](https://github.com/quanntm1206/FA26AI71-vision-adas/blob/app/exp-lane-phone-fps/docs/reports/lane/phone_lane_fps_v1.md)
- `GS3` = [app/exp-lane-phone-fps: docs/reports/lane/phone_lane_gs_v3.md](https://github.com/quanntm1206/FA26AI71-vision-adas/blob/app/exp-lane-phone-fps/docs/reports/lane/phone_lane_gs_v3.md)
- `STREAMS` = [app/exp-lane-phone-fps: docs/reports/lane/lane_full_report/streams.json](https://github.com/quanntm1206/FA26AI71-vision-adas/blob/app/exp-lane-phone-fps/docs/reports/lane/lane_full_report/streams.json)
- `STATIC` = [app/exp-lane-phone-fps: docs/reports/lane/lane_full_report/static.json](https://github.com/quanntm1206/FA26AI71-vision-adas/blob/app/exp-lane-phone-fps/docs/reports/lane/lane_full_report/static.json)
- `E5` = [app/exp-lane-phone-fps: docs/reports/e5/E5_report.md](https://github.com/quanntm1206/FA26AI71-vision-adas/blob/app/exp-lane-phone-fps/docs/reports/e5/E5_report.md); `E5B` = `docs/reports/e5/phone_bench_v1.json`; `E5F` = `docs/reports/e5/phone_fps_v1.json` (same branch)
- Code (branch app/exp-lane-phone-fps): `CLR` = `apps/android/app/src/main/java/com/fa26ai71/adas/marking/ClrnetLaneRuntime.kt`, `DEC` = `.../marking/ClrnetDecoder.kt`, `PA` = `apps/android/app/src/proto/java/com/fa26ai71/adas/proto/ProtoActivity.kt`, `AP` = `.../proto/AdasPipeline.kt`, `ORT` = `.../proto/ProtoOrt.kt`, `LV` = `.../proto/LaneVariants.kt`, `TP` = `.../proto/ThermalPolicy.kt`, `VR` = `.../proto/VideoReplay.kt`, `GR` = `apps/android/app/build.gradle.kts`

Note: everything was read with `git show <branch>:<path>`; nothing was modified. Raw phone logs are not in git (`D:\FA26AI71_lane_phone\runs*` per LFR §12), so per-stage numbers beyond what the reports/JSON contain could not be checked.

## 1. What LANE_FULL_REPORT.md says (model, accuracy, phone FPS, problems, next steps)

### Takeaway
The lane model on the phone is **CLRNet-R18, 800×320, fp32 ONNX, run on ONNX Runtime Android 1.20 on the CPU with the XNNPACK EP (4 threads)**. It costs about 282 ms per call static (≈3.5 calls/s) and about 374–380 ms in the live stream. After 2–3 minutes, though, the Samsung A73 hits Android thermal SEVERE and the thermal policy throttles lane calls, so sustained lane output is only **0.48 to 1.16 lane results/s**. The pipeline (detector) runs at **≈3.3 FPS** over 10 minutes. The authors' own conclusion is that the lane rate is thermally bound. They argue that the model itself is no longer the main limit.

### Cited Findings
- Model choice: CLRNet-R18 CULane test F1 79.14 ± 0.23 (paper 79.58), chosen over LaneATT-R18 74.95 and UFLD-R18 69.44 — [LFR §1, §3](https://github.com/quanntm1206/FA26AI71-vision-adas/blob/app/exp-lane-phone-fps/docs/reports/lane/LANE_FULL_REPORT.md)
- Sept-30 deployment roles: "CLRNet = accuracy model, UFLD = fallback, LaneATT = Android candidate". The app nevertheless ships CLRNet (default `clrnet800`) — [LFR §2](https://github.com/quanntm1206/FA26AI71-vision-adas/blob/app/exp-lane-phone-fps/docs/reports/lane/LANE_FULL_REPORT.md); [LV](https://github.com/quanntm1206/FA26AI71-vision-adas/blob/app/exp-lane-phone-fps/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/LaneVariants.kt)
- Phone: Samsung Galaxy A73 5G (SM-A736B, Snapdragon 778G: 1×A78 2.4 GHz + 3×A78 2.2 GHz + 4×A55). Tested on USB, not charging, screen on, app `AdasProto` (`apps/android`, flavor `proto`) — [LFR §9.1](https://github.com/quanntm1206/FA26AI71-vision-adas/blob/app/exp-lane-phone-fps/docs/reports/lane/LANE_FULL_REPORT.md)
- Detector, which shares the phone and was held fixed during the study: `yolo11n_e5_544x960_fp16` TFLite on the GPU delegate. Lane: CLRNet-R18 800×320 ONNX on ORT Android 1.20 (CPU / XNNPACK EP), decoder `ClrnetDecoder` — [LFR §9.1](https://github.com/quanntm1206/FA26AI71-vision-adas/blob/app/exp-lane-phone-fps/docs/reports/lane/LANE_FULL_REPORT.md)
- App-path CULane VAL F1: 800 fp32 0.805368; 800 int8 0.804093; 640 fp32 0.795347; 640 int8 0.795476; 800 GridSample rewrite 0.805368; 800 split 0.805381. On PC, the int8 backbone+neck CULane test F1 is 0.7927 vs 0.7934 for fp32 — [LFR §3](https://github.com/quanntm1206/FA26AI71-vision-adas/blob/app/exp-lane-phone-fps/docs/reports/lane/LANE_FULL_REPORT.md)
- Static infer p50 on the A73 (330 CULane VAL images): 800 fp32 default 423 ms; int8 272 ms (G1 parity 0.827 FAIL); 640 fp32 346 ms (G2 F1 −2e-5 FAIL); 640 int8 251 ms (G1 0.750 FAIL); 640 split GPU 345 ms; **800 fp32 XNNPACK 4 threads 282 ms (−33 %, G1 1.000) → default** — [LFR §9.2, §9.4](https://github.com/quanntm1206/FA26AI71-vision-adas/blob/app/exp-lane-phone-fps/docs/reports/lane/LANE_FULL_REPORT.md)
- Thread and EP sweep: XNNPACK 2 threads 440.5 ms, 3 threads 340.9 ms, 4 threads 282.2 ms; plain CPU EP with 4 threads 422.1 ms; **NNAPI EP fp32 1265.7 ms, fp16 1268.9 ms (3× slower, "ops fall back through NNAPI's CPU path")** — [STATIC](https://github.com/quanntm1206/FA26AI71-vision-adas/blob/app/exp-lane-phone-fps/docs/reports/lane/lane_full_report/static.json); [LFR §9.6](https://github.com/quanntm1206/FA26AI71-vision-adas/blob/app/exp-lane-phone-fps/docs/reports/lane/LANE_FULL_REPORT.md)
- Before the study (sync lane, policy v1): pipeline 1.26 FPS over 10 min, and the app stopped at 279 s. Lane output was 0.12 results/s over minutes 4–10 — [LFR §1](https://github.com/quanntm1206/FA26AI71-vision-adas/blob/app/exp-lane-phone-fps/docs/reports/lane/LANE_FULL_REPORT.md)
- New default (async + XNNPACK 4 + ThermalPolicy v4): pipeline 3.31 FPS; lane 1.95 results/s in minute 1 and 1.16/s over minutes 4–10 (×2.44 vs v2, ×9.9 vs v1); no CRITICAL; SKIN max 44.7 °C — [LFR §1, §9.6](https://github.com/quanntm1206/FA26AI71-vision-adas/blob/app/exp-lane-phone-fps/docs/reports/lane/LANE_FULL_REPORT.md)
- Problems and limitations listed by the authors:
  - The lane rate is thermally bound on the A73.
  - Each configuration has one 10-min run, and ambient temperature was not controlled.
  - G3 (event agreement) cannot be measured at about 2.4 FPS, because a clip gives only 2–3 events.
  - **v4's headroom loop never released.** Logged headroom stayed between 0.783 and 1.09, never reaching HI = 1.10, so v4 behaved like v3.
  - The difference between v4 and v3 (v3 hit CRITICAL) has not been shown to repeat.

  Source: [LFR §9.7, §11](https://github.com/quanntm1206/FA26AI71-vision-adas/blob/app/exp-lane-phone-fps/docs/reports/lane/LANE_FULL_REPORT.md)
- Next steps and methods not run:
  - ≥ 3 repeat runs of v4 and v6, runs longer than 10 min, controlled ambient.
  - Re-choose the headroom thresholds (e.g. HI ≈ 0.95, LO ≈ 0.90).
  - Test ORT intra-op spin off (M1). It was "not tested", because the bench had no switch.
  - Motion- or ROI-gated lane skipping. Not run because it "changes model behaviour; needs its own accuracy protocol".
  - **QNN (Hexagon) EP. Not run because it is "not in the app's `onnxruntime-android` package; would need a custom ORT build".**
  - int8 and 640 were rejected because they fail G1/G2.

  Source: [LFR §9.7, §9.8](https://github.com/quanntm1206/FA26AI71-vision-adas/blob/app/exp-lane-phone-fps/docs/reports/lane/LANE_FULL_REPORT.md)
- The Task 2 report summarises phone feasibility as "CLRNet fp32 p50 378–423 ms (~2.4–2.6 fps); int8 measured p50 273 ms (~3.7 fps) — not real-time", against CLRNet 8.5 ms on a PC GPU — [lane/exp-task2-repro: docs/reports/Task2_Lane/Bao_cao_Lane_Task2_FA26AI71.md l.25, l.32](https://github.com/quanntm1206/FA26AI71-vision-adas/blob/lane/exp-task2-repro/docs/reports/Task2_Lane/Bao_cao_Lane_Task2_FA26AI71.md)

### Inferences
- At 282 ms (static) or about 374 ms (stream) per call, the model alone could give about 2.7–3.5 lane calls/s if heat were not a factor. The observed sustained 0.48–1.16/s is set by the thermal policy's `laneEveryNth` and FPS cap (see §3).
- In absolute terms, the model is still heavy for a CPU path: 13 GMAC-class at 800×320, based on 8.52 GMACs at 640×256 per E5 scaled by area. That figure is my estimate and does not come from the repo. Every CPU call adds heat, so energy per lane call is the real lever.

### Gaps
- Phone Android version, ambient temperature, and the exact ORT build flags are not given.
- No power (mW) or energy-per-inference measurement exists in the repo.

## 2. What each branch contains about lane on phone

### Takeaway
All phone-lane work is on **`origin/app/exp-lane-phone-fps`**: 22 commits from `05e4bcd` to `c1c0393`, with the Android code, variants, bench scripts, protocols and results. **That branch is NOT merged into `origin/release/fa26ai71-20261104`**, which only has the earlier E5 phone bench via `app/exp-e5-phone-bench`. `origin/main` is just an init commit (`fcd3b5d chore: initialize ADAS research workspace`).

### Cited Findings
- `app/exp-lane-phone-fps` HEAD `c1c0393` is titled "lane phone: protocol v4 results, ThermalPolicy v4 as app default, full lane report". Its history includes:
  - `81caf70` async lane mode
  - `f07a4ff` LaneVariants (640 int8, 640 split TFLite GPU + ORT head)
  - `01ac79d` xnnpack4 default
  - `f8b7de2` GridSample rewrite node-name fix
  - `30c9db4` ThermalPolicy v2 default

  Source: `git log origin/app/exp-lane-phone-fps`
- `git merge-base --is-ancestor origin/app/exp-lane-phone-fps origin/release/fa26ai71-20261104` → false. The release HEAD `63a9a60` merges `object/feat-object-report` and `app/exp-e5-phone-bench` (`ae1d7c0`) — `git log origin/release/fa26ai71-20261104`
- `app/exp-e5-phone-bench` (HEAD `a12a044`) has the E5 phone bench: `ClrnetLaneRuntime.kt`, `ClrnetDecoder.kt`, `e5_phone_variants.json`, BenchActivity. Its CLRNet static numbers on the A73 (total = pre + infer + post, p50) are 640×256 fp32 351–352 ms; 800×320 fp32 430–431 ms; 800 int8 279–280 ms — [E5](https://github.com/quanntm1206/FA26AI71-vision-adas/blob/app/exp-lane-phone-fps/docs/reports/e5/E5_report.md)
- Exported model files and assets (`LV`):
  - `models/clrnet-r18.onnx` (800×320 fp32)
  - `clrnet-r18.int8.backbone_neck.onnx`
  - `clrnet-r18-e5-640x256.onnx` and its int8 build
  - split variants: `*.bn_fp16.tflite` backbone on the TFLite GPU delegate plus `*.head.onnx` on ORT
  - GridSample-rewritten `*.gs.onnx`

  Each asset is pinned by SHA-256. ONNX I/O: input `images` [1,3,H,W], output `predictions` [1,192,78] — [LV](https://github.com/quanntm1206/FA26AI71-vision-adas/blob/app/exp-lane-phone-fps/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/LaneVariants.kt); [E5](https://github.com/quanntm1206/FA26AI71-vision-adas/blob/app/exp-lane-phone-fps/docs/reports/e5/E5_report.md)
- Runtime dependencies: `onnxruntime-android:1.20.0`, LiteRT `litert`, `litert-gpu`, `litert-gpu-api` 1.4.2 — [GR l.115–120](https://github.com/quanntm1206/FA26AI71-vision-adas/blob/app/exp-lane-phone-fps/apps/android/app/build.gradle.kts)
- Scripts on `app/exp-lane-phone-fps:scripts/phone/`:
  - `clrnet_gridsample_rewrite.py`, `clrnet_split.py` (onnx2tf 1.28.8), `clrnet_split_check.py`
  - `lane_app_path_val.py`, `lane_fps_stats.py`, `lane_fps_report.py`, `lane_full_report_charts.py`
  - `push_bench.ps1` (stages `lane`, `stream`, `cleanup`), `e5_phone_bench.py`

  Source: `git ls-tree -r origin/app/exp-lane-phone-fps scripts/phone`
- `quan/rv2-lane-object-20261002` has the PC-side `scripts/export_quan_lane_onnx.py` (opset 18 default; UFLD 800×288 with ImageNet mean/std; CLRNet/LaneATT loaders) and `scripts/stage_android_lane_model.py`. It also has a PC parallel-pipeline bench folder named `bench_rtx5060ti_v1_INVALID_lane_on_cpu`, which is PC, not phone — [quan/rv2-lane-object-20261002: scripts/export_quan_lane_onnx.py](https://github.com/quanntm1206/FA26AI71-vision-adas/blob/quan/rv2-lane-object-20261002/scripts/export_quan_lane_onnx.py)
- `lane/exp-task2-repro` holds the Vietnamese Task-2 lane report (accuracy, CARLA, marking type, A73 events). It has phone feasibility only as a summary line (see §1) — [Bao_cao_Lane_Task2](https://github.com/quanntm1206/FA26AI71-vision-adas/blob/lane/exp-task2-repro/docs/reports/Task2_Lane/Bao_cao_Lane_Task2_FA26AI71.md)

### Inferences
- Whoever builds from `release/fa26ai71-20261104` gets the older lane path: no XNNPACK-4 default, no ThermalPolicy v2–v4, and probably sync lane. `PA` comments say async became the default in commit `30c9db4` on the lane-fps branch. Any optimisation work should start from `app/exp-lane-phone-fps`.

### Gaps
- I did not diff the release branch's `ProtoActivity.kt` line by line to confirm its exact lane defaults (sync vs async, threads).

## 3. Where the time goes (capture, conversion, resize, inference, post-process, render, threading)

### Takeaway
In the static bench, **inference is about 98 % of the lane call**: 800 fp32 has infer 423.2 ms vs total 430.7 ms, so pre+post ≈ 7.5 ms. Within inference, **the CLRNet head (ROI GridSample/ScatterND, many small ops) is the hot spot on the phone CPU: about 230 ms** vs about 96 ms for the backbone on the GPU in the split model. The app path also has several full-frame Bitmap copies and Kotlin per-pixel loops. They are small next to inference but add CPU heat.

### Cited Findings
- Static breakdown, E5 bench (300 CULane VAL images, p50): clrnet800 fp32 infer 423.2 ms / total 430.7 ms; int8 272.3 / 279.6; 640 fp32 345.4 / 351.4 ms. So pre-processing plus decode costs about 6–7.5 ms — [E5B `latency.culane_lat_r1_*`](https://github.com/quanntm1206/FA26AI71-vision-adas/blob/app/exp-lane-phone-fps/docs/reports/e5/phone_bench_v1.json)
- Split timing on the A73:
  - clrnet800_split_gs: backbone (TFLite fp16 GPU) 96.1 ms, **head (ORT CPU) 230.7 ms**, NCHW/NHWC copy 98.5 ms; total 425 ms
  - 640: 63.5 / 230.4 / 65.3 ms

  The report concludes that the "split graph… does not pay off: the head alone costs 230 ms on the phone CPU and the NCHW/NHWC copies 65–98 ms" — [GS3](https://github.com/quanntm1206/FA26AI71-vision-adas/blob/app/exp-lane-phone-fps/docs/reports/lane/phone_lane_gs_v3.md)
- The CLRNet head (GridSample, ScatterND, many small ops) takes about 54 % of the time even on a PC CPU (4 threads: backbone+neck 21 ms, head 25 ms), despite few MACs. All 97 backbone+neck nodes ran on the GPU, per logcat — [V1 §1](https://github.com/quanntm1206/FA26AI71-vision-adas/blob/app/exp-lane-phone-fps/docs/reports/lane/phone_lane_fps_v1.md)
- The GridSample→Gather rewrite is exact and 27 % faster on the PC head, but slower on the phone: 433.6 vs 423 ms with default threads, and 317 vs 282 ms with xnnpack4. The rewritten split model with xnnpack4 failed to load — [GS3](https://github.com/quanntm1206/FA26AI71-vision-adas/blob/app/exp-lane-phone-fps/docs/reports/lane/phone_lane_gs_v3.md)
- ORT session config:
  - `ALL_OPT`
  - for `xnnpack<n>`: `setIntraOpNumThreads(1)` + `addXnnpack(intra_op_num_threads=n)`
  - for NNAPI: `addNnapi()` (+ `USE_FP16`)
  - spin on by default

  There is no QNN or GPU EP for ORT in the app — [ORT `openLane`](https://github.com/quanntm1206/FA26AI71-vision-adas/blob/app/exp-lane-phone-fps/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/ProtoOrt.kt)
- Lane pre-processing (`ClrnetLaneRuntime.run`):
  - `Bitmap.createBitmap` crops the lower 320/590 of the CULane-aspect crop (cut 270).
  - `Bitmap.createScaledBitmap(part, 800, 320, true)` (bilinear) resizes it.
  - `getPixels` → IntArray.
  - **A Kotlin loop over 256,000 pixels** writes a new `FloatArray(3*800*320)` (BGR/255, no mean/std, NCHW).
  - `OnnxTensor.createTensor(FloatBuffer.wrap(x))` builds the input; the output is copied into a new FloatArray.

  `lastInferMs` times only the network call — [CLR](https://github.com/quanntm1206/FA26AI71-vision-adas/blob/app/exp-lane-phone-fps/apps/android/app/src/main/java/com/fa26ai71/adas/marking/ClrnetLaneRuntime.kt)
- Post-processing: `ClrnetDecoder.decode` does a softmax over 192 priors (conf ≥ 0.4), sorts, runs Kotlin lane NMS (threshold 50 px, top-4) and maps 72 rows back to 1640×590 frame coordinates. There is no polynomial fitting. It is cheap: about 192×78 floats — [DEC](https://github.com/quanntm1206/FA26AI71-vision-adas/blob/app/exp-lane-phone-fps/apps/android/app/src/main/java/com/fa26ai71/adas/marking/ClrnetDecoder.kt)
- More lane-thread work: on every 3rd lane result, `MarkingRuntime.process` runs on `pixelsOf(bitmap)`, a full-frame ARGB copy (marking type = a small CNN on strips), followed by a `LaneEventEngine.update`. These are timed separately as `markMs` and `laneEventsMs` in `metrics.csv` — [AP `runLaneModel`/`produceLane`](https://github.com/quanntm1206/FA26AI71-vision-adas/blob/app/exp-lane-phone-fps/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/AdasPipeline.kt)
- Camera path:
  - CameraX `ImageAnalysis` targets 1280×720 (16:9) with `STRATEGY_KEEP_ONLY_LATEST` and `OUTPUT_IMAGE_FORMAT_RGBA_8888`.
  - `image.toBitmap()`, then a **full rotated copy** via `Bitmap.createBitmap(..., Matrix.postRotate)`.
  - In async mode, another **full `bitmap.copy(ARGB_8888)`** is made for the lane thread on every lane submit.

  Source: [PA `selector`/`startCamera`/`upright`/`processFrame`](https://github.com/quanntm1206/FA26AI71-vision-adas/blob/app/exp-lane-phone-fps/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/ProtoActivity.kt)
- Video-replay path (used by every stream benchmark: clip `a73_130656_10min.mp4`, recorded at 1920×1080 per the Task-2 report):
  - MediaCodec ByteBuffer output → copy of the Y/U/V planes → `Yuv420ToNv21.convert` (Kotlin)
  - → **`YuvImage.compressToJpeg(q=90)` then `BitmapFactory.decodeByteArray`**: a JPEG encode+decode round-trip for every decoded frame.
  - The decoder thread drops frames when `inferBusy`.

  Source: [VR `yuvToBitmap`](https://github.com/quanntm1206/FA26AI71-vision-adas/blob/app/exp-lane-phone-fps/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/VideoReplay.kt)
- Threading:
  - `analysisExecutor` (detector + pipeline), `laneExecutor` (single thread, `laneInFlight` gate, latest frame only), `loadExecutor`, `guardExecutor`.
  - The UI thread only receives `overlay.state` via `runOnUiThread`. In replay mode, the decoded bitmap is also set as the overlay background on the UI thread.

  Inference is not on the main thread — [PA](https://github.com/quanntm1206/FA26AI71-vision-adas/blob/app/exp-lane-phone-fps/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/ProtoActivity.kt)
- The thermal policy caps throughput (`ThermalPolicy.decide`):

  | Thermal state | FPS cap | Lane rate |
  |---|---|---|
  | NONE | 8 | lane/3 |
  | LIGHT | 6 | lane/3 |
  | MODERATE | 5 | lane/5 |
  | SEVERE (v2) | 2.5 | lane/5 |
  | SEVERE (v3) | 2.5 | lane/2 |
  | SEVERE (v4) | 2.5 | lane/2 or /5 by `getThermalHeadroom` (HI 1.10 / LO 1.05) |
  | SEVERE (v5) | 2.5 | lane/3 |
  | SEVERE (v6) | 2.0 | lane/2 |

  CRITICAL, battery ≥ 45 °C, or battery ≤ 15 % stops inference — [TP](https://github.com/quanntm1206/FA26AI71-vision-adas/blob/app/exp-lane-phone-fps/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/ThermalPolicy.kt)
- The authors' own bottleneck statement: "After ~3 min the A73 sits in SEVERE; ThermalPolicy v2 caps 2.5 FPS with lane on every 5th frame → at most 0.5 lane results/s, no matter how fast the model is. The model is no longer the limit (380 ms → up to 2.6 calls/s)" — [GS3](https://github.com/quanntm1206/FA26AI71-vision-adas/blob/app/exp-lane-phone-fps/docs/reports/lane/phone_lane_gs_v3.md)
- Thermal observations: SEVERE begins at SKIN 40–42.4 °C. Going from cool to MODERATE takes about 60–90 s, and to SEVERE about 110–190 s. SEVERE persists even after SKIN falls back to 40 °C (Android hysteresis). Faster configurations reach SEVERE sooner — [V1 §2, §5](https://github.com/quanntm1206/FA26AI71-vision-adas/blob/app/exp-lane-phone-fps/docs/reports/lane/phone_lane_fps_v1.md)
- int8 does not work as a fix because "ORT Android 1.20 gives different lane results than ORT 1.26 on the PC (different QDQ kernels)" → int8 G1 parity is 0.827 — [V1 §1](https://github.com/quanntm1206/FA26AI71-vision-adas/blob/app/exp-lane-phone-fps/docs/reports/lane/phone_lane_fps_v1.md)

### Inferences
- Per frame there are at least three full-frame Bitmap allocations: toBitmap, the rotate copy, and the async lane copy. Each lane call adds a crop and a scaled bitmap. Every third lane call also makes a full-frame `getPixels` copy for marking. With the JPEG round-trip in replay, all of this adds CPU load and GC pressure on the same big cores that XNNPACK-4 uses. That is a plausible reason the stream lane call (374–380 ms) is about 35 % slower than static (282 ms), along with DVFS throttling. The authors only attribute it to "CPU contention" (V1: async lane about 10 % slower than sync).
- XNNPACK with 4 threads on the SD778G (1+3 A78 cores) occupies every big core. The detector's CPU-side work and the video decode/JPEG path then compete with it, which is consistent with heat being the binding constraint.
- The head's ROI-gather ops (GridSample/ScatterND), at 230 ms on CPU, are the main compute hotspot. Moving only the backbone to the GPU leaves it in place, and the layout copies cost 65–98 ms on top. A GPU or NPU path would need the head rewritten (or decoded on the CPU from simpler outputs), with NHWC end-to-end to avoid copies.
- Camera RGBA output plus Kotlin float conversion avoids a YUV→RGB step in app code. The replay path, however, is not representative of the camera path: it runs YUV→NV21→JPEG→Bitmap.

### Gaps
- There is no per-stage split (pre / infer / decode / marking / events / render) for the live stream in the committed JSON. `metrics.csv` has `markMs` and `laneEventsMs` columns, but the raw logs are not in git.
- The Kotlin pre-processing cost (crop + scale + 256k-pixel loop) was not measured on its own. Only the total-minus-infer of about 7 ms is known (static bench, BenchRunner path).
- The cost of the camera (CameraX) path was not benchmarked. All stream numbers come from the video-replay path.

## 4. End-to-end FPS vs pure-inference FPS on the test phone

### Takeaway
On the Samsung A73 (SD778G):
- Pure lane inference: 282 ms (XNNPACK 4), i.e. about 3.5 calls/s.
- Pure detector inference: about 62–73 ms (≈14 FPS).
- With lane off, the detector-only pipeline runs at 9.6 FPS for 10 min.
- With lane on, the 10-minute pipeline ranges from 1.26 FPS (old sync, v1) to **3.31 FPS** (current default).
- Lane results drop from about 1.9/s in minute 1 to **1.16/s sustained**.
- At a smaller detector input (320×576), turning the sync lane on drops the pipeline from **25.2 to 4.8 FPS**.

### Cited Findings
- Detector-only (lane off) stream, 544×960 fp16 GPU: 9.58 FPS mean over 600 s, det p50 65.8 ms, max thermal MODERATE. With the (sync) lane on: 3.64 FPS. At 320×576 GPU: lane off 25.23 FPS, lane on 4.84 FPS (det p50 27 ms). Deployed yolov8s int8 320: lane on 3.19 vs lane off 5.06 FPS — [E5F `stream`](https://github.com/quanntm1206/FA26AI71-vision-adas/blob/app/exp-lane-phone-fps/docs/reports/e5/phone_fps_v1.json)
- First 2 min (cool) under protocol v1: sync 800 fp32 3.92 FPS; async 800 fp32 6.07; async 800 int8 + XNNPACK 4 **9.51** (≈ lane-off level of 9.6). 10-min FPS was only 1.6–2.9, because every configuration reached SEVERE after 110–190 s and spent 350–440 of 600 s in SEVERE — [V1 TL;DR, §2](https://github.com/quanntm1206/FA26AI71-vision-adas/blob/app/exp-lane-phone-fps/docs/reports/lane/phone_lane_fps_v1.md)
- 10-min streams (async, xnnpack4):

  | Policy | fps_10min | det p50 ms | lane p50 ms | lane age p50/p95 ms | lane/s min 4–10 | SEVERE s | Notes |
  |---|---|---|---|---|---|---|---|
  | v2 | 2.990 | 69.1 | 379.5 | 873 / 2102 | 0.476 | 480 | |
  | v3 | 2.925 | | 372 | | 1.040 | | CRITICAL 50 s, stopped at 546 s |
  | **v4 (default)** | **3.308** | 69.7 | 374.0 | 721 / 1335 | **1.162** | 410 | SKIN 44.7 °C |
  | v5 | 3.233 | | | | 0.800 | | |
  | v6 | 2.970 | | | | 0.955 | | SKIN 43.3 °C |

  Source: [STREAMS](https://github.com/quanntm1206/FA26AI71-vision-adas/blob/app/exp-lane-phone-fps/docs/reports/lane/lane_full_report/streams.json); [LFR §9.6](https://github.com/quanntm1206/FA26AI71-vision-adas/blob/app/exp-lane-phone-fps/docs/reports/lane/LANE_FULL_REPORT.md)
- Lane results/s per minute under v4: 1.95, 0.90, 0.90, 0.98, 1.20, 1.20, 1.18, 1.20, 1.18, 1.18. Under the old sync v1: 1.18, 0.57, 0.50, 0.50, 0.32, then 0 from minute 6 — [LFR §9.6](https://github.com/quanntm1206/FA26AI71-vision-adas/blob/app/exp-lane-phone-fps/docs/reports/lane/LANE_FULL_REPORT.md)
- The v4 pipeline FPS gain over v2 (3.3 vs 2.99) is "mostly because these runs reached SEVERE later"; det p50 is 69–70 ms in every run — [LFR §9.7](https://github.com/quanntm1206/FA26AI71-vision-adas/blob/app/exp-lane-phone-fps/docs/reports/lane/LANE_FULL_REPORT.md)
- E5 notes that "A73 numbers do not transfer to the Galaxy Tab S9 FE (E5 target)" — [E5](https://github.com/quanntm1206/FA26AI71-vision-adas/blob/app/exp-lane-phone-fps/docs/reports/e5/E5_report.md)
- Reference points: on a PC RTX 5060 Ti, lane + marking p95 is 53.35 ms. The whole pipeline on an RTX 4060 runs at 14–18 FPS — [LFR §8](https://github.com/quanntm1206/FA26AI71-vision-adas/blob/app/exp-lane-phone-fps/docs/reports/lane/LANE_FULL_REPORT.md)

### Inferences
- Gap analysis for the current default:

  | Measure | Value |
  |---|---|
  | Lane model capability (static) | ≈ 3.5 calls/s |
  | Lane model in stream | ≈ 2.7 calls/s |
  | Policy ceiling, cool (8 FPS / 3) | 2.67/s |
  | Policy ceiling, SEVERE v2 (2.5 / 5) | 0.5/s |
  | Policy ceiling, SEVERE v4 (2.5 / 2) | 1.25/s |
  | Observed sustained | 1.16/s |

  The sustained lane rate therefore sits at the policy ceiling, and the ceiling is there because of heat. Raising it needs **less energy per frame** rather than lower latency alone. Options include:
  - an accelerator path for the whole CLRNet: a GPU or Hexagon NPU via QNN/TFLite with an NPU-friendly head;
  - a lighter lane model (e.g. UFLD-style row-anchor nets with no ROI gather);
  - removing redundant full-frame Bitmap copies and the replay JPEG round-trip;
  - temporal or ROI gating.

  These are inferences, not tested in the repo.
- The detector alone also heats the phone. The lane-off 544×960 run reached MODERATE but not SEVERE in 10 min, while lane-on runs reach SEVERE in about 2–3 min. That points to the CPU lane (4 big cores at 100 %) as the main heat source.

### Gaps
- No pure-inference FPS figure from a sustained (hot) state exists. Static benches ran at thermal ≤ MODERATE.
- No measurement exists on the E5 target device (Galaxy Tab S9 FE).
- No measured cost exists for the camera-path render/overlay (`ProtoOverlayView`).
