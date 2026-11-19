# E5: phone students (nano detector + CLRNet-R18 640x256) — report

Machine m1quan-5060ti (RTX 5060 Ti 16 GB, WSL 10 GB RAM). Output `D:\FA26AI71_d4\out\E5_m1quan-5060ti_20261101\`,
zip `E5_m1quan-5060ti_20261101.zip` (0.29 GB) sha256 `a2c7eb94a8c520653bc8bcbf752d3189815b5289787f19cc9a7c5e2e3b6e2312`
(re-hashed with `sha256sum` after packaging, same value). Plan locked before training: `plan_locked.json` + `.sha256`
(detector), `plan_locked_lane.json` + `.sha256` (lane). Code: branch `object/exp-e5-phone-students` (`object_rv2/e5/`), last code commit `ab8b6e0`.
No phone evaluation (out of scope). BDD test, CULane test and the sealed sets were not used.

## Class set and gates
- W2/R5 decision (`w2_decision.json`): R5 NO-WIN, so the 7 classes `[0,1,2,3,4,6,7]` stay; G1 = 0.5673 (TFLite fp16 mAP50, 7 classes, BDD val).
- D1 sanity: 7-class mAP50 0.6303 (target 0.6293 ± 0.005, PASS), sha `f5d7772f`.
- Data-loader workers: bench 2 / 3 / 4 before `lock` (`out/e5_workers_bench.json`): 2 chosen (8.68 it/s, min free RAM 2629 MB; 3 workers 8.48 it/s, 1560 MB).

## Detector runs (BDD val 10,000 images, 7 classes, conf 0.001, IoU 0.7)

| Run | Model | Seed | Data | mAP50 .pt @960 rect | mAP50 .pt 544x960 | mAP50 TFLite fp16 544x960 | G1 | mAP50-95 .pt | AP50 ped / bicycle | Params | GFLOPs 960x544 | Train h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D-a | yolo26n | 17 | BDD RFS | 0.5742 | 0.5743 | 0.5742 (e2e and no-e2e) | PASS | 0.3436 | 0.630 / 0.476 | 2.51 M | 7.58 | 6.4 |
| D-b | yolo11n | 17 | BDD RFS | **0.5800** | 0.5748 | 0.5748 | PASS | 0.3461 | 0.625 / 0.483 | 2.59 M | 8.32 | 5.3 |
| D-c | yolo11n | 29 | BDD RFS | 0.5762 | 0.5746 | 0.5745 | PASS | 0.3451 | 0.624 / 0.493 | 2.59 M | 8.32 | 5.4 |
| D-d | yolo11n | 17 | BDD RFS + A73 fold A (298 frames x10) | 0.5826 | 0.5789 | **0.5788** | PASS | 0.3460 | 0.626 / 0.494 | 2.59 M | 8.32 | 5.8 |
| D1 (reference) | yolov8s ft960 | 17 | | 0.6303 | | | | 0.3797 | 0.691 / 0.528 | | | |

- Winner by .pt mAP50 (`winner.json`): yolo11n (D-b 0.5800 vs D-a 0.5742). G1 passes for the winner on both seeds (D-b 0.5748, D-c 0.5745).
- G3: pedestrian AP50 is 0.06–0.07 below D1 and bicycle 0.03–0.05 below D1 for every nano run.
- TFLite fp16 loses ≤ 0.0001 against the .pt at the same 544x960 input; the drop from 0.580 to 0.575 is the input size (544x960 letterbox vs rect 960).
- D-d overlap check (`D-d/overlap_check.json`): 298 train frames (fold A) vs 299 held-out frames (fold B): no filename, image sha256 or session overlap. Pack ids are the BDD 10-class ids.
- D-d is evaluated here only on BDD val. Its A73 effect needs the fold B held-out score, not run in E5.
- Each run directory has `best.pt`, `*_544x960.onnx` (opset 17), `*_float16.tflite`, `io_shapes.json`, `results.csv`, `result.json`.

## Lane (CLRNet-R18, CULane, img 640x256, seed 17)
- Anchor: reference ckpt `14.pth` (sha db2824a8) on CULane VAL with the official C++ evaluator: F1 0.8038 (target 0.799 ± 0.01, PASS).
- L-a: last trained epoch 9 (CLRNet stops at `total_iter` = 55,545 steps, as the reference run; deviation `last_epoch`).
  CULane VAL F1 **0.7942** (P 0.8646, R 0.7344), G4 ≥ 0.779 PASS, `test_used: false`. Checkpoint sha `72b77ed0…`.
- ONNX: input `images` [1,3,256,640], output `predictions` [1,192,78], same tensor names and order as the deployed ONNX `a6f17c53` (only H/W differ);
  11.8 M params, 8.52 GMACs at 640x256.

## Deviations (`deviations.json`, 8 entries)
1. `lane_before_detector`: Part L ran before Part D (plan U3).
2. `root_train_script`: lane trained with the repository-root `scripts/train_official_lane.sh` (val split only), not the older copy that evaluates CULane test every epoch.
3. `workers`: lane data-loader workers 0 → 2 from ckpt 5.pth (GPU at 32 %).
4. `disk_below_60GB`: D: had 33 GB free at preflight (< 60 GB in the brief, > 25 GB stop limit).
5. `last_epoch`: lane final checkpoint = epoch 9 (see above).
6–7. `tflite_val` (D-a): the first TFLite val failed (`Got 960 but expected 544`); fixed in `ab8b6e0`, D-a re-validated.
8. `tflite_val_method`: Ultralytics val forces a square imgsz and `rect=False` for TFLite, so val runs with the letterbox patched to 544x960 (`e5.val_544`);
   checked on 300 images: .pt official 0.5681, .pt 544 0.5672, TFLite 0.5671.

## Limits
- One machine, 2 seeds for the winner only; no CI between D-a and D-b (0.006 apart).
- No on-device latency or accuracy (out of scope).

## Samsung A73 bench (part P, protocol `phone_bench_protocol_v1.json`, locked before the first run)
App `AdasProto` BenchActivity (branch `app/exp-e5-phone-bench`), LiteRT 1.4.2 Interpreter for the TFLite detector, onnxruntime-android
1.20.0 for CLRNet. Sets: first 330 BDD val images and first 330 CULane val images (30 warm-up + 300 scored); no test split; images deleted
from the phone after the runs. A73 numbers do not transfer to the Galaxy Tab S9 FE (E5 target).

| Parity (phone vs PC replica of the app code, same file) | Value | Gate |
|---|---|---|
| A: \|mAP50 phone - PC\| (7 classes, 300 images) | GPU 0.0034 (0.5863 vs 0.5829), CPU 0.0049 | <= 0.01 PASS |
| C: precision / recall at conf 0.30 | <= 0.003 / <= 0.002 | <= 0.02 PASS |
| D: PC boxes matched at IoU >= 0.5 | 0.9945 of 2,741 | >= 0.95 PASS |
| L: images with every CLRNet 640 lane matched (mean \|dx\| <= 2 px) | 0.997 | >= 0.95 PASS |

| Latency (total = pre + infer + post, p50, 3 rounds, thermal status max 2) | ms |
|---|---|
| yolo11n 544x960 fp16, LiteRT GPU | 88-89 |
| yolo11n 544x960 fp16, LiteRT CPU 4 threads | 430-431 |
| yolov8s int8 320 ONNX (deployed) | 71 |
| CLRNet 640x256 fp32 (E5) | 351-352 |
| CLRNet 800x320 fp32 / int8 (deployed) | 430-431 / 279-280 |

Chart `phone_bench_v1_latency.png` (`scripts/phone/plot_phone_bench.py`), data `phone_bench_v1.json`.
Reading: the E5 detector runs and matches the PC on the A73; on the GPU it is 18 ms slower than the deployed 320 model but sees a
544x960 input. CLRNet 640x256 is 18 % faster than the deployed 800x320 fp32 but slower than its int8 build (no int8 build of the 640 model yet).
