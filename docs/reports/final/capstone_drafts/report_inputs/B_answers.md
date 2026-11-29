# B1 to B5: checks of the statements in Chapter IV.4.6 of the 17/11 report

Method: every statement was compared with the code, the args files and the protocol on disk on 2026-11-26 (line numbers are from the files as they are today; the Kotlin and PowerShell files moved since the K15 pass of 2026-11-17, so the K15 line numbers in `E:/wt_report/docs/reports/final/report_inputs/B_answers.md` are stale for `run_app_test_queue.ps1`, `ProtoActivity.kt`, `ThermalPolicy.kt` and `RunConfig.kt`). No experiment was run.

Short names: `D5` = `D:/FA26AI71_d4/out/E5_m1quan-5060ti_20261101` (E5 outputs), `LS` = `D:/FA26AI71_lane_student`, `PROTO` = `E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json`, `KT` = `E:/wt_app_test/apps/android/app/src`, `QUEUE` = `E:/wt_app_test/scripts/phone/run_app_test_queue.ps1`, `TRAIN` = `E:/wt_lane_student/scripts/lane/train_ufldv2_student.py`.

| # | Verdict | One line |
|---|---|---|
| B1 | TRUE | 30 epochs, lr0 0.002, imgsz 960, TFLite fp16 544x960, gate 0.5673 all match. Start weights are the stock `yolo11n.pt`, not D1; "D1 recipe" means the recipe only. The gate is a 7-class number. |
| B2 | PARTIAL | Distillation from CLRNet is TRUE. "QDQ 16-bit per-channel" is FALSE as worded: activations u16, weights u8 per channel. The student uses CULane labels and the CLRNet output together. |
| B3 | TRUE | Greedy IoU matching and constant-velocity extrapolation, no Kalman filter. |
| B4 | description | Cleaner v3 and smoother v2 are given below (2 to 3 sentences each plus lines). |
| B5 | TRUE | F13 = F12 + smoother v2 + lane spacing by speed. The definition changed once (amendment 1g to amendment 2). |

## B1. D-b: YOLO11n, seed 17, BDD RFS, D1 recipe, TFLite fp16 544x960, gate mAP50 >= 0.5673 — TRUE

| Item in the sentence | Value on disk | Source |
|---|---|---|
| Model and start weights | `model: /home/admin_mugen/e5_weights/yolo11n.pt`, `pretrained: true`, `distill_model: null`. This is the stock Ultralytics `yolo11n.pt` (COCO-pretrained). It is not initialised from D1 and not distilled. The hash of the local `yolo11n.pt` is not recorded in the files read. | `D5/D-b/train/args.yaml:3`, `:18`, `:87`; `E:/wt_e5/object_rv2/e5/e5.py` `RUNS` block (D-b: `yolo11n.pt`, seed 17, data `bdd`) |
| Seed | 17 | `D5/D-b/train/args.yaml:22` |
| Data | BDD100K RFS list `bdd100k_det_rfs/train_rfs.txt`, 78,904 lines (69,863 unique images), 7 classes | `D5/D-b/train/args.yaml:4`; `D5/plan_locked.json:100` (`train_list`), `:114` (`train_classes`) |
| Epochs, lr0, imgsz, optimizer, batch | 30, 0.002, 960, SGD, 16 | `D5/D-b/train/args.yaml:5`, `:80`, `:9`, `:20`, `:8`; recipe defined once in `E:/wt_e5/object_rv2/e5/e5.py` (`RECIPE`; comment "D1 recipe (args.yaml of d1_rfs_s17 ...) with epochs 30 / patience 0 from the E5 brief") |
| "D1 recipe" | The recipe, not the weights. `lrf 0.1`, `warmup_epochs 0`, `close_mosaic 3` are D1's values, not the E5 brief's (0.01 / 3 / 10) | `D5/plan_locked.json:98` (`recipe_source`) |
| Export | TFLite fp16, input 544 high x 960 wide, file `D-b_544x960_float16.tflite`; the export log shows input shape (1, 3, 544, 960) | `D5/D-b/result.json:41`, `:65` (`input_hw`); `D5/D-b_tflite_export.log:9` |
| Gate | G1 = BDD val 10k, 7-class mAP50 of the exported TFLite fp16 >= 0.5673. D-b TFLite fp16: mAP50 0.5748087599163968, `G1_pass: true`. D-b best.pt: 0.5800377428433305. | `D5/plan_locked.json:19`, `:24`; `D5/D-b/result.json:43`, `:70`, `:10` |

Also usable: D-b was picked over D-a by best.pt mAP50 at imgsz 960 (`D5/winner.json:5`, `:7`); the best epoch by the Ultralytics fitness proxy is 29 (`D5/D-b/result.json:36`). The sentence in the report should say "7-class mAP50" because the 10-class D1 number (0.5849 in the object report) is a different quantity.

## B2. UFLDv2 student 800x320: CLRNet teacher, QDQ 16-bit per channel, Hexagon HTP, gate VAL F1 >= 0.755368 — PARTIAL

| Part of the sentence | Finding | Source |
|---|---|---|
| Input and backbone | 800x320 input; torchvision ResNet-18 with ImageNet weights (`IMAGENET1K_V1`), 1x1 conv to 8 channels, flatten, FC to 512 (hidden 512 from the args), FC to 4 lanes x 72 rows x (100 + 2) | `E:/wt_app_test/scripts/lane/ufldv2_student.py:16-18`, `:26-35`; `LS/stage2_l0.25_seed43/args.json` (`hidden 512`, `grid 100`) |
| Distilled from CLRNet | TRUE. The teacher is CLRNet-R18 (`clrnet-r18.onnx`) run on the CULane train images; the loss adds a KL term to a Gaussian (sigma 1 cell) around the teacher x with weight 0.25 | `TRAIN:6` (docstring), `:123-134` (`loss_fn`, KL at `:133`); `LS/teacher_train/meta.json`; `E:/wt_week_lane/docs/reports/lane/phone_lane_ufld_student_protocol_v1.json:11` |
| Which labels | Both. The cross-entropy terms use the CULane ground truth (location per row anchor, existence flag); the KL term uses the CLRNet output | `TRAIN:3-6`, `:126-127` (CE), `:133` (KL) |
| Epochs and optimizer | 30 epochs, AdamW lr 1e-3, weight decay 1e-4, one-cycle (pct_start 0.03), batch 32, checkpoint every 5 epochs; deployed model = seed 43, epoch 20 | `TRAIN:183-185`, `:203-204`, `:212-213`, `:218`; protocol `:10`; `G:/My Drive/ADAS/lane_student_gpu_20261110/ufldv2s800_student_export_report.json` (`selection.deployed`) |
| "QDQ 16-bit per-channel" | FALSE as worded. Activations u16, weights u8 per channel (`--act u16 --per-channel`), 300 CULane train images for calibration, from the seed 43 epoch 20 ONNX. u8 activations failed the parity gate (G1 0.617). Write "16-bit activations, 8-bit per-channel weights". | `PROTO:243` (model line), `:245-246` (VAL of `u16_pc`, `u16`), `:254-259` (G1 values), `:275` (verdict) |
| Hexagon HTP | TRUE. onnxruntime QNN, HTP v68; VAL F1 on ORT CPU 0.768517; HTP p50 about 19 ms (18.85 and 18.96 in two conditions); 330 of 330 frames on the HTP. F11, F12, F13 use this model. | `PROTO:241-277`, `:269-270`, `:280` (F11); `QUEUE:336` (F13 `lane_model = "ufldv2s800_htp"`) |
| Gate 0.755368 | = 0.805368 (CLRNet VAL F1) - 0.05, registered as the mean of 3 seeds | `E:/wt_week_lane/docs/reports/lane/phone_lane_ufld_student_protocol_v1.json:20`; `PROTO:83` |

Checkpoint choice: per run the saved epoch (every 5) with the best VAL full F1 (official CULane evaluator); the test set is not used (`phone_lane_ufld_student_protocol_v1.json:17`). The distillation weight was chosen on seed 17 only from {0.25, 0.5, 1.0} (`LS/results/stage2_weight_choice.json`). Three seeds were trained with 0.25; the best saved epochs are seed 17 epoch 15, seed 29 epoch 15, seed 43 epoch 20 (export report, key `selection`). The rule that picks the best seed is not written in the protocol; it is visible only in `selection.deployed`. The deployed value is therefore the maximum of 18 VAL numbers and is slightly optimistic as a VAL estimate. VAL full F1 of the deployed checkpoint: PyTorch 0.768571, fp16 TFLite 0.768669 (`LS/results/stage2_l0.25_seed43_ep20.json`; `.../ufldv2s800_student_app_val_fp16.json`).

## B3. "The app uses its own light tracker (SimpleTracker)" — TRUE

`KT/proto/java/com/fa26ai71/adas/proto/SimpleTracker.kt`. It is an IoU-greedy tracker with constant-velocity extrapolation. There is no Kalman filter and no appearance feature.
- Match: every (track, detection) pair with IoU >= 0.3 is a candidate (`:19`); candidates are sorted by IoU, highest first, and assigned greedily, one detection per track (`:36-50`). The class label is not used.
- Life cycle: unmatched detections start new tracks (`:70-75`); an unmatched track keeps its id for `maxAge = 5` frames (`:20`, `:65-69`) but only tracks seen in the current frame are returned (`:79-82`).
- Frames without a detector run: `predict()` moves each box by a velocity estimate (exponential average, 0.5 old + 0.5 new, `:60`) for at most `maxPredictFrames = 2` consecutive calls (`:22`, `:87-96`). Range and TTC are carried over from the last real detection, not recomputed on the moved boxes (`DetSchedule.kt`, `KeyframeCarry`; text in `PROTO:161`, `:211`).
- The PC pipeline does not use it. It runs BoT-SORT at imgsz 960 (`E:/wt_report/object_rv2/export/make_pipeline_object.py:102`, `"tracker": "botsort"`; `E:/wt_report/docs/reports/object/FA26AI71_Object_Report.md:43`).

## B4. What lane cleaner v3 and lane smoother v2 do

Both act on the row-anchor lanes of the student in the live app pipeline. The parity (G1) and benchmark numbers use the raw model output (`PROTO:289` describes the post-processing).

**Lane cleaner v3** (`KT/main/java/com/fa26ai71/adas/marking/LaneCleaner.kt:10-13` doc, constants `:19-25`, `tol` at `:89`). The student gives one x per row anchor, so its lanes are jagged and the far end can bend onto a neighbouring marking. The cleaner replaces each lane by a smooth curve: (1) RANSAC line over all point pairs at least 10 px apart in y, inliers within 12 px; (2) least-squares quadratic on the inliers; (3) keep the points within 14 px of that curve, refit once, output the curve at those rows. Lanes with fewer than 2 points are dropped. Version 3 lets the tolerance grow linearly with distance, x1.5 at the top of the crop (`FAR_GAIN = 0.5`, `:22`; `PROTO:331`). Recorded effect: share of frames with a "bar" across lanes 0.49 raw, VAL F1 0.774805 for QDQ with cleaner v3 (`PROTO:293`, `:336`, `:348`; verdict `:364` "keep v3").

**Lane smoother v2** (`KT/main/java/com/fa26ai71/adas/marking/LaneSmoother.kt:13-14` doc, constructor `:18-21`, grow rule `:50-53`, hold `:59-61`; v2 parameters `holdMs = 400`, `growRate = 0.3` at `PROTO:379`). Each new lane is matched to the previous smoothed lane (smallest mean |dx| over shared rows, at most 70 px) and the rows are averaged 0.5 new + 0.5 old (v1). v2 adds two rules: a lane that no new result matches is kept unchanged for up to 400 ms of frame time, and a matched lane shrinks to its new far end at once but grows by only 0.3 of the difference per result. The HUD draws lanes interpolated between results; warnings, ego corridor, lane events and CSV logs use the real lanes (`PROTO:380-382`). Measured with F12L against F13 (`E:/wt_app_test/docs/reports/app/app_fps_v1.md:80`): far-end jumps over 40 px 19.6 % to 11.0 % (left), 10.2 % to 6.4 % (right). That change combines the smoother with the speed spacing of B5, so it is not an effect of the smoother alone.

## B5. F13 = F12 + smoother v2 + lane about every 3 m (N = 2 to 8 frames) — TRUE

- Amendment 1g first defined F13 as F12 + `lane_every = speed` (one lane per about 3 m, N = round(3 m / v x fps) clamped to 2..8, no speed or FPS gives 3, thermal spacing wins when larger): `PROTO:366-369`.
- Amendment 2 redefined F13 before any F13 run: "F12 + lane_smooth v2 + lane_every speed" (`PROTO:395`; statement of redefinition `:374-377`). The report wording matches amendment 2, not 1g.
- Code: `KT/proto/java/com/fa26ai71/adas/proto/LaneSchedule.kt:16-19` (`DIST_M = 3.0`, `MIN_N = 2`, `MAX_N = 8`, `FALLBACK_N = 3`), `everyNth` at `:25-26`; `ProtoActivity.kt:1627-1631` applies `LaneSchedule.withPolicy(...)` over the thermal `laneEveryNth`.
- Run definition: `QUEUE:336`: `F13 = lane_model ufldv2s800_htp; thermal_policy app_v9; replay_pipeline on; det_schedule adaptive; lane_every speed; lane_smooth v2`. F12 (`QUEUE:332`) is the same without the last two keys. Chain: F12 = F11 + thermal policy app_v9 + lane cleaner and smoother v1 (amendments 1d, 1e); F11 = F7 with the student on the HTP (`PROTO:280`); F7 = F4 + adaptive detector schedule (`PROTO:161`).
- Measured, 3 runs, battery, 1200 s (`E:/wt_app_test/docs/reports/app/app_fps_v1.md:72-76`): FPS 0 to 5 min 14.44 (gate 15, FAIL), warn rate 5 to 20 min 12.17 (gate 10, pass), lane results per second 1.52 against 3.65 for F12L, per-frame lane agreement with CLRNet 0.843 against 0.856 (non-inferiority margin 0.03, pass, `:84`). The app default lane model is still CLRNet RFS (F0), not F13 (`PROTO:406`).
