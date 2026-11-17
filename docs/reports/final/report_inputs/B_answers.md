# B1 to B5: checks of the report's architecture and training statements

Paths: `E:/wt_e5` is the E5 worktree, `E:/wt_app_test` the app worktree, `E:/wt_lane_student` the lane student worktree, `D:/FA26AI71_d4/out/E5_m1quan-5060ti_20261101/` the E5 output folder (copies of its logs are under `A_logs/D-*/`, same line numbers). Line numbers are from the files as they are on disk on 2026-11-17.

| # | Verdict |
|---|---|
| B1 | TRUE. One detail to state: the start weights are the stock Ultralytics `yolo11n.pt`, not D1; the "D1 recipe" is the recipe only. The mAP50 gate is a 7-class number. |
| B2 | TRUE except the quantisation wording. Weights are 8-bit per channel and activations are 16-bit. The student learns from the CULane labels and from CLRNet at the same time. |
| B3 | TRUE. `SimpleTracker` is a greedy IoU matcher with a constant-velocity box prediction on frames without a detection. There is no Kalman filter. |
| B4 | Description below (cleaner v3 and smoother v2). |
| B5 | TRUE, with the definition changed once: amendment 1g defined F13 with the speed-based lane spacing only, amendment 2 redefined it to include smoother v2. |

---

## B1. D-b: YOLO11n seed 17, BDD RFS, D1 recipe, TFLite fp16 544x960, gate mAP50 >= 0.5673

**TRUE.**

| Item in the sentence | Value on disk | Source |
|---|---|---|
| Model and init | `model: /home/admin_mugen/e5_weights/yolo11n.pt`, `pretrained: true`, `distill_model: null`. Stock Ultralytics `yolo11n.pt` (COCO-pretrained as published by Ultralytics). The hash of the local file is not recorded in the files I read. Not initialised from D1 and not distilled. | `A_logs/D-b/args.yaml:3`, `:18`, `:87`; `A_logs/D-b/train_meta.json:2`; `E:/wt_e5/object_rv2/e5/e5.py:49-50` (`RUNS`, D-b = `yolo11n.pt`, seed 17, data `bdd`) |
| Seed | 17 | `args.yaml:22`; `e5.py:50` |
| Data | BDD100K RFS list `bdd100k_det_rfs`, 78,904 lines (69,863 unique images), 7 classes (ids 0,1,2,3,4,6,7) | `args.yaml:4` and the `classes:` block; `D:/FA26AI71_d4/out/E5_m1quan-5060ti_20261101/plan_locked.json` (`data.train_list`, `data.train_classes`) |
| Epochs, lr0, imgsz, optimizer | 30, 0.002, 960, SGD (batch 16) | `args.yaml:5`, `:80`, `:9`, `:20`, `:8`; recipe defined once in `e5.py:30-35` (`RECIPE`, comment "D1 recipe (args.yaml of d1_rfs_s17 ...) with epochs 30 / patience 0 from the E5 brief") |
| "D1 recipe" | The recipe only. `plan_locked.json` `recipe_source`: lrf 0.1, warmup_epochs 0, close_mosaic 3 are D1's values, not the brief's (0.01 / 3 / 10) | `plan_locked.json` (`recipe_source`) |
| Export | TFLite fp16, input 544 high x 960 wide (`input_hw [544, 960]`), file `D-b_544x960_float16.tflite`. The export log shows the input shape (1, 3, 544, 960). | `A_logs/D-b/result.json:41`, `:65-68`; `D-b_tflite_export.log:9`; `plan_locked.json` (`exports.tflite_fp16.imgsz`) |
| Gate | G1: BDD val 10k, **7-class** mAP50 of the exported TFLite fp16 >= 0.5673. D-b TFLite fp16: mAP50 0.574809, `G1_pass: true`. best.pt: 0.580038. | `plan_locked.json:19` (`G1_threshold`), `:24` (`G1`); `A_logs/D-b/result.json:43`, `:70`, `:10` |

Other facts the text can use: D-b won the pick against D-a (yolo26n, 0.574228) on best.pt mAP50 at imgsz 960: 0.580038 vs 0.574228 (`D:/FA26AI71_d4/out/E5_m1quan-5060ti_20261101/winner.json`). The best epoch by the Ultralytics fitness proxy is 29 of 30 (`result.json:36`). The same TFLite file measured on the phone is a separate result (E5 report).

## B2. UFLDv2 student 800x320: CLRNet teacher, QDQ 16-bit per channel, Hexagon HTP, gate VAL F1 >= 0.755368

**TRUE except "QDQ 16-bit per-channel".**

| Part of the sentence | Finding | Source |
|---|---|---|
| 800x320, backbone | ResNet-18 (ImageNet init), 1x1 reduce, FC 2000 to 512, FC to 4 lanes x 72 rows x (100 + 2). Input 800x320. | `E:/wt_app_test/scripts/lane/ufldv2_student.py:18` (800, 320), `:29-30` (ResNet-18), `:31-39` |
| Teacher is CLRNet | Yes, distillation. The teacher is `clrnet-r18.onnx` (sha256 `a6f17c53...f2d4`), run on all 88,880 CULane `train_gt` images at 800x320. The student minimises a KL term to a Gaussian (sigma 1 cell) around the teacher x with weight 0.25. | `A_logs/ufldv2s800_student/teacher_train_meta.json`; `E:/wt_lane_student/scripts/lane/train_ufldv2_student.py:6` (loss docstring), `:123-134` (`loss_fn`, KL at `:133`); `args_stage2_l0.25_seed43.json` (`distill 0.25`); protocol `E:/wt_week_lane/docs/reports/lane/phone_lane_ufld_student_protocol_v1.json:11` |
| Labels | **Both.** The cross-entropy terms use the CULane ground-truth lanes (loc per row anchor and the existence flag); the KL term uses the CLRNet outputs. | `train_ufldv2_student.py:3-6`, `:126-127` (CE on GT), `:129-134` (KL on teacher) |
| Epochs | 30 epochs, AdamW lr 1e-3, one-cycle, batch 32; checkpoints every 5 epochs. Deployed model: seed 43, epoch 20. | `train_ufldv2_student.py:183-185`, `:204`; `A_logs/ufldv2s800_student/args_stage2_l0.25_seed43.json`; `ufldv2s800_student_export_report.json` (`selection.deployed`) |
| QDQ | Activations **u16**, weights **u8 per channel** (`--act u16 --per-channel`), calibrated on 300 CULane train images (seed 17), exported from the seed 43 ep20 ONNX. So "16-bit per-channel" is wrong; write "16-bit activations, 8-bit per-channel weights". u8 activations failed the parity gate (G1 0.617). | `E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json:243`, `:253-262` (G1 values), `:275` |
| Hexagon HTP | Yes. onnxruntime-android-qnn 1.29.0, HTP v68, no CPU fallback. VAL F1 on ORT CPU 0.768517; HTP p50 about 19 ms; 330 of 330 frames ran on the HTP. Verdict GO. F11, F12, F13 use this model. | `app_fps_protocol_v1.json:241-277` (spike_7_qnn_htp; F11 definition `:280`); `E:/wt_app_test/scripts/phone/run_app_test_queue.ps1:235` (F13 `lane_model = "ufldv2s800_htp"`) |
| Gate 0.755368 | 0.805368 (CLRNet VAL F1) minus 0.05. Registered as the mean of 3 seeds. Deployed checkpoint: 0.768571 (PyTorch), 0.768669 (fp16 TFLite). | `phone_lane_ufld_student_protocol_v1.json:20`; `app_fps_protocol_v1.json:83`, `:249`; `A_logs/ufldv2s800_student/results/stage2_l0.25_seed43_ep20.json`, `ufldv2s800_student_app_val_fp16.json` |

How the checkpoint was chosen: see `A_logs/ufldv2s800_student/README.md`.

## B3. "The app uses its own light tracker (SimpleTracker)"

**TRUE.** It is an IoU-greedy tracker with a constant-velocity extrapolation, no Kalman filter and no appearance feature. File: `E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/SimpleTracker.kt`.

- Association: every (track, detection) pair with IoU >= 0.3 is a candidate (`:19`, `:36-39`). Candidates are sorted by IoU, highest first (`:42`), and assigned greedily, one detection per track (`:45-50`). The class label is not used in the match.
- New and lost tracks: unmatched detections start new tracks (`:70-75`). Unmatched tracks are kept in memory for `maxAge = 5` frames to keep the id (`:20`, `:65-69`), but only tracks seen in the current frame are returned (`:79-82`).
- Frames without a detector run (detector keyframes): `predict()` moves each box by a velocity estimate, an exponential average (0.5 old, 0.5 new) of the per-frame change of centre and size (`:57-61`), for at most `maxPredictFrames = 2` consecutive calls (`:22`, `:85-90`). Range and TTC are carried from the last real detection (`KeyframeCarry`, `DetSchedule.kt`), never computed on the extrapolated boxes.
- The PC pipeline does not use this tracker: it runs BoT-SORT at 960 (`docs/reports/object/FA26AI71_Object_Report.md:43`, `:55`, `:143`; `object_rv2/export/make_pipeline_object.py:102`).

## B4. What lane cleaner v3 and lane smoother v2 do

Both work only on the row-anchor lanes of the student in the live app pipeline. The benchmark and the parity (G1) numbers use the raw model output (`app_fps_protocol_v1.json:289`).

**Lane cleaner v3** (`E:/wt_app_test/apps/android/app/src/main/java/com/fa26ai71/adas/marking/LaneCleaner.kt:6-14`, constants `:17-21`, tolerance function `tol`). The student picks one x per row anchor, so its lanes are jagged and the far end often bends onto a neighbouring marking (a "bar" across two lanes). The cleaner replaces each lane by a robust smooth curve: (1) a RANSAC line over all point pairs at least 10 px apart in y, inliers within 12 px; (2) a least-squares quadratic on the inliers; (3) it keeps the points within 14 px of that curve, refits once, and outputs the curve at those rows. Lanes left with fewer than 2 points are dropped. Version 3 lets the tolerance grow linearly with distance, x1.5 at the top of the crop (`FAR_GAIN = 0.5`, `:19-20`). Evidence in the protocol: the share of frames with a bar across lanes falls from 0.49 (raw) to 0.0, VAL F1 goes from 0.7685 (raw) to 0.774805 (QDQ, v3) (`app_fps_protocol_v1.json:286-300` for v2, `:331-364` for v3).

**Lane smoother v2** (`.../marking/LaneSmoother.kt:5-15` doc, constructor `:17-21`, EMA `:48`, length rule `:50-54`, hold `:58-63`; v2 parameters `holdMs = 400`, `growRate = 0.3` in `app_fps_protocol_v1.json:379`). Each new lane is matched to the previous smoothed lane (smallest mean |dx| over shared rows, at most 70 px). Matched rows are averaged with the previous result: 0.5 new + 0.5 old (v1). v2 adds two rules: a lane that no new result matches is kept unchanged for up to 400 ms of frame time (so a lane that flickers out for one result does not disappear), and a matched lane's far end shrinks at once but grows by only 0.3 of the difference per result (the far end no longer jumps). The HUD draws interpolated lanes between results; warnings, the ego corridor, lane events and the CSV logs use the real lanes (`app_fps_protocol_v1.json:378-385`). Measured effect (F12L to F13, `docs/reports/app/app_fps_v1.md`, amendment 2 table): far-end jumps over 40 px 19.6 % to 11.0 % (left), 10.2 % to 6.4 % (right); that change combines the smoother with the speed-based spacing of B5.

## B5. F13 = F12 + smoother v2 + lane about every 3 m (N = 2 to 8 frames)

**TRUE.**

- Amendment 1g first defined F13 as F12 plus `lane_every = speed`: the lane runs once per about 3 m of travel, `N = round(3 m / v * fps)` clamped to 2..8, no speed or no FPS estimate gives 3, and the thermal policy's spacing wins when it is larger (`app_fps_protocol_v1.json:366-372`, F13 at `:369`).
- Amendment 2 redefined F13 before any F13 run: "F12 + lane_smooth v2 + lane_every speed" (`app_fps_protocol_v1.json:395`; `:374-377` states the redefinition). So the report's wording matches amendment 2, not 1g.
- Code: `E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/LaneSchedule.kt:12-22` (`DIST_M = 3.0`, `MIN_N = 2`, `MAX_N = 8`, `FALLBACK_N = 3`, speeds below 0.5 m/s are treated as 0.5 m/s) and `withPolicy` (the larger of the thermal spacing and the speed spacing).
- Run definition: `E:/wt_app_test/scripts/phone/run_app_test_queue.ps1:235`: `F13 = lane_model ufldv2s800_htp; thermal_policy app_v9; replay_pipeline on; det_schedule adaptive; lane_every speed; lane_smooth v2`. F12 (`:230`) is the same without the last two.
- Chain of definitions: F12 = F11 + thermal policy app_v9 + lane cleaner and smoother v1 (amendments 1d, 1e; `app_fps_protocol_v1.json:286-326`); F11 = F7 with the student on the HTP (`:280`); F7 = F4 + adaptive detector schedule (`:161`).
- Measured (3 runs, battery, 1200 s; `docs/reports/app/app_fps_v1.md`, amendment 2): F13 FPS 0 to 5 min 14.44 (gate 15, fails), warn rate 5 to 20 min 12.17 (gate 10, passes), lane results per second 1.52 against 3.65 for F12L, per-frame lane agreement with CLRNet 0.843 against 0.856 (non-inferiority margin 0.03, passes). The default app lane is still CLRNet (F0), not F13.
