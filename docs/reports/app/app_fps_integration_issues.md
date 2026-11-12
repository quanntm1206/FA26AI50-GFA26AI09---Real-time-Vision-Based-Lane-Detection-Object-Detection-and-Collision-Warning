# AdasTest FPS work: integration issues and fixes (2026-11-11 .. 12)

Galaxy A73 (SM7325, Adreno 642L, Hexagon v68), branch `app/exp-test-20261110`, protocol `app_fps_protocol_v1` (+ amendments 1, 1b, 1c, 1d).
Each entry: symptom → root cause (evidence) → fix (commit) → status. Data folders are outside git (`E:/adastest_data`).

## Measurement / runner

| # | Symptom | Root cause (evidence) | Fix | Status |
|---|---|---|---|---|
| 1 | A2_r3 / A3_r3 ran on USB power | queue started while the cable was in | `Wait-Unpowered` in the queue; runs moved to `A_usb_powered_deviation` | fixed |
| 2 | waiter fired on old log lines | case-insensitive match over the whole log | `-cmatch` on new lines only | fixed |
| 3 | group F demo failed | 10-min clip missing; then locked screen | 20-min clip; wake + `wm dismiss-keyguard` before each run | fixed |
| 4 | summarize merged group C into A | config key had no group | key = group + variant | fixed |
| 5 | KITTI at 3.3 Hz gave no TTC | EKF-h drops a track after `max_gap_s` 0.25 s | `DetSchedule.leadGapForces` (≤ 0.2 s between real detections with a lead), amendment 1b | fixed (df216d5) |
| 6 | spike runner: "model missing" | `files/` does not exist before the first launch | `mkdir -p files` before `cp` | fixed (3c33e25) |
| 7 | no progress 03:45-11:30 (8 h lost) | spike activity used `Theme.NoDisplay` and finished on a worker thread → Android killed it (signal 9, "must call finish() before onResume"); console window also stuck | `Theme.Translucent.NoTitleBar`; campaign windows minimized | fixed (8860db4) |
| 8 | VAL F1 runs died at ~1000 images | `Executor.map` submitted all 9675 images (~29 GB) → OOM kill in the 9 GB WSL VM (dmesg) | bounded chunks of 64 | fixed (9f0023c) |
| 9 | `nohup` jobs died | `wsl -e` session exit kills them | detached `Start-Process wsl ... -WindowStyle Minimized` | fixed |
| 10 | F9_r1 invalid | charger plugged at 13:53:22, 1.5 min into the run (`ACTION_POWER_CONNECTED`) | moved to `main/P_deviation` + README; rerun later | open (rerun) |
| 11 | screen captures during F11_r1 (15:02, 4 screenshots + 1 failed screenrecord) | user-reported lane glitches investigated live | noted as a minor deviation of F11_r1 | noted |
| 12 | first HTP app bench folders deleted | `Remove-Item` instead of rename before the cv2 rerun | G1 scores + sha256 kept in `replica/g1_tolerant_ufldv2s800_htp*.json`, README in `fps_bench/lane` | process error, recorded |

## Model / runtime integration

| # | Symptom | Root cause (evidence) | Fix | Status |
|---|---|---|---|---|
| 13 | student lane G1 0.943 (fp16 GPU) | fp16 accumulation on the Adreno GPU (lateral error) | `ufldv2s800_gpu_fp32` (precision loss off): 0.950, 1.67x slower | used for F2-F10 |
| 14 | LiteRT 2.x looked 2-3x faster | spike timed `run()` only (no per-call input write / output read) | not a go until an I/O-inclusive rerun + parity D | open |
| 15 | QDQ u8 lane: VAL 0.762 but G1 0.617 | 8-bit activations too coarse per image | u16 activations | rejected u8 |
| 16 | QDQ u16 lane G1 0.913 on HTP | per-tensor weight scales | per-channel weights (`--per-channel`): HTP 0.950 | fixed |
| 17 | HTP lane in the app G1 0.930 | Android Canvas filtered resize ≠ cv2 INTER_LINEAR used in training / replica | `QnnLaneRuntime` always uses `Cv2BilinearResize` (+3 ms): 0.953 | fixed (c19b15b) |
| 18 | adastest needs the QNN EP | `onnxruntime-android` 1.20 has no QNN | adastest flavor on `onnxruntime-android-qnn` 1.29.0, legacy jniLibs packaging, `uses-native-library libcdsprpc.so`; other flavors unchanged | fixed (c19b15b) |
| 19 | F0-F10 comparability vs the new ORT | ORT version changes the ORT-CPU models (vehicle type) | F0-F10 keep APK df216d5 (`apk/app-adastest-debug_df216d5.apk`), F11 uses the HTP APK | managed |

## Lane quality on the phone (user report 2026-11-12 15:00: lanes jump, bars across two lanes)

Evidence (`E:/adastest_data/media/F11_htp_screens`, scripts `lane_jump_compare.py`, PC ORT / TFLite on the A73 test clip):
- HTP outputs dumped on the phone for 80 clip frames decode to clean lanes close to fp32 → **not an HTP numerics bug**.
- With the app crop (top 0.17) fp32 **and** QDQ show the same bars; bars (two neighbouring row anchors, |dx| > 150 px) in 51 % (fp32) / 49 % (QDQ) of
  310 frames, 46 % with no crop → the row-anchor student's per-row argmax jumps to the neighbouring line / barrier on this road (domain gap vs
  CULane). Every student variant (F2-F11) has it; CLRNet (F0) does not use this decoder.
- Frame-to-frame jitter ~40 px (1640 scale, 10 Hz) for fp32, fp16 and QDQ alike; QDQ agrees with fp32 (5 px) on 70 % of clip frames (CULane: 95 %).

Fix (amendment 1d, live pipeline only; the bench / G1 keeps the raw model output):
- `LaneCleaner` (Kotlin + `scripts/phone/lane_clean.py` mirror): split a lane at sideways steps > 30 + 6·|dy| px (CULane scale), keep the
  longest run plus runs that continue it → bars 51 % → 0 % on the clip, lanes per frame unchanged (3.41).
- `LaneSmoother`: match each lane to the previous frame's (mean |dx| ≤ 70 px), EMA 0.5 on shared rows.
- Not in the runtimes: with the cleaner applied to both phone and replica, G1 moved 0.953 → 0.940 (HTP) / 0.950 → 0.970 (GPU fp32) because a
  cut near the threshold amplifies tiny phone-vs-PC differences; G1 stays a raw-model parity gate.
- VAL F1 (CULane 9675, `eval_student_onnx_val.py --clean`): QDQ u16_pc 0.7685 → **0.7718** (curve 0.6326 → 0.6416), fp32 0.7685 → 0.7716
  (curve 0.6298 → 0.6396): the cleaner removes false points, accuracy goes up, gate 0.755368 kept.
- Object / TTC of F11_r1 vs F7_r1 (same clip): lead range on 0.53 vs 0.51 of frames, frame-to-frame |Δrange| p90 1.36 vs 1.47 m, TTC on 0.47 vs
  0.52 of frames, lane_state flips 0.3 vs 0.4 per min → no regression except slightly fewer TTC frames (to recheck over 3 rounds).
- Pending: phone run with the cleaner APK (after the measured runs).

## Results so far (round 1, battery, 1200 s, clip a73_130656_20min)

| Variant | Lane | FPS 0-5 min | warn_rate 5-20 min | det_rate | Note |
|---|---|---|---|---|---|
| F4 | student fp32 GPU | 8.33 | 8.25 | 8.25 | replay pipeline + app_v8 |
| F7 | student fp32 GPU | 9.75 | 9.11 | 5.52 | + adaptive detector schedule |
| F8 | student fp32 GPU | 10.99 | 10.87 | 3.62 | fixed every 3rd: det_rate < 5 Hz minimum |
| F11 | student QDQ u16 HTP | 10.97 | **10.80** | 6.48 | T10 met on round 1; T15 (15) not met |
| F11U | student QDQ u16 HTP, uncapped | **17.50** | 14.75 | 7.61 | ceiling: the app_v8 caps, not the models, now limit F11 |
| F0 | CLRNet RFS CPU (app default) | 5.46 | 4.58 | 4.58 | baseline |

## Update 16:42: lane cleaner v2 (user: lanes still "rối" on F12_r1 screenshots, 16:39)
- F12_r1 screenshots (media/F12_screens) still showed the top of the dashed lane bending onto the right line: a gradual sweep (~5 px of x per px
  of y over several rows), below the v1 step limit (real side lanes have that slope too). Old app (CLRNet RFS) draws straight, clean lines.
- v2 replaces the run-splitting by a robust smooth fit per lane: RANSAC line (all point pairs >= 10 px apart in y, inliers within 12 px CULane),
  least-squares quadratic on the inliers, points within 12 px of it, refit, output the curve. Renders (media/F12_screens/cleaner_v2_raw_vs_clean.png,
  app crop, QDQ ORT CPU at t = 205 / 300 / 520 / 800 s): bars and zig-zags gone, lanes straight on the markings; limits: a sharp curve whose raw
  output is broken gives a short straight piece (t = 300 s), a lane occluded by a car shifts a little (t = 520 s).
- F12_r1 ran with the v1 APK (cb35444); F12_r2 onward uses the v2 APK (lane post-processing only, FPS-neutral).
- VAL F1 with cleaner v2 (CULane 9675): QDQ u16_pc **0.774127** (curve 0.643975), fp32 0.774245 (curve 0.642963); raw 0.7685, v1 0.7718.
- F12_r1 (HTP lane, app_v9, cleaner v1 APK): FPS 0-5 min 13.94, warn_rate 5-20 min 11.90, det_rate 6.61; thermal NONE 465 / LIGHT 606 / MODERATE 125
  samples (caps 20 / 17 / 12), battery max 37.0 C, 1200 s: L3 holds on this run. T10 met, T15 not yet (13.9).
- Cleaner v3 (180bc8d, amendment 1f): VAL F1 QDQ u16-pc **0.774805** (curve 0.64482), fp32 0.774769 — ≥ v2 (0.774127 / 0.774245); bars 0 %, kinks 0.3 %,
  mean lane y-span 212 → 215 px (raw 225). Kept. Phone look check pending (A73 travels with the user).
