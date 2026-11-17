# UFLDv2 student 800x320 (`ufldv2s800`, the lane model of F13)

Evidence for the training and the checkpoint choice of the 800x320 lane student that runs in the app (variants F11 to F13, lane on the Hexagon HTP after QDQ export). All files here are text copies. The training code and the original run folders stay where they are (paths below).

## What the model is

| Item | Value | Source |
|---|---|---|
| Backbone | torchvision ResNet-18, ImageNet init (`IMAGENET1K_V1`), then 1x1 conv 512 to 8 channels, flatten, FC 2000 to 512, ReLU, FC to 4 x 72 x (100 + 2) | `E:/wt_app_test/scripts/lane/ufldv2_student.py:29-39` (backbone), `:16-18` (4 lanes, 72 rows, 800x320). `hidden=512`, `grid=100` from `args_stage2_l0.25_seed43.json` |
| Input | CLRNet crop (CULane rows >= 270 of 590) resized to 800x320, BGR / 255 | `E:/wt_lane_student/scripts/lane/train_ufldv2_student.py:5` and `preprocess()` in the same file |
| Labels | CULane `train_gt` (88,880 images). Per lane slot and per row anchor a cell index from the GT polyline, plus a present / absent flag | `train_ufldv2_student.py:3-5` |
| Teacher | CLRNet-R18 ONNX `clrnet-r18.onnx`, sha256 `a6f17c53...f2d4`, run on all 88,880 train images (CPU) at 800x320 | `teacher_train_meta.json` (copy of `D:/FA26AI71_lane_student/teacher_train/meta.json`) |
| Loss | `CE(loc, present rows) + CE(exist) + distill * KL(student cell logits, Gaussian sigma 1 cell around the teacher x)`. Both the GT labels and the teacher output are used. `distill = 0.25` for the deployed model | `train_ufldv2_student.py:6` (docstring), `:123-134` (`loss_fn`; CE at `:126-127`, KL at `:133`). `distill 0.25` in `args_stage2_l0.25_seed43.json` |
| Optimizer | AdamW lr 1e-3, weight decay 1e-4, OneCycle (pct_start 0.03), batch 32, 30 epochs (83,310 iterations), checkpoint saved every 5 epochs | `train_ufldv2_student.py:183-185, 204`; `args_stage2_l0.25_seed43.json`; protocol `E:/wt_week_lane/docs/reports/lane/phone_lane_ufld_student_protocol_v1.json:10-11` |
| Augmentation | horizontal flip with slot order reversed, x-shift of +-40 px, brightness / contrast jitter | `train_ufldv2_student.py:7` and `CULaneRows.__getitem__` (`dx = random.randint(-40, 40)`, CULane 1640-px scale) |

## How the checkpoint was chosen

1. Per run, the saved epoch (every 5) with the best VAL full F1 (official CULane evaluator `eval_subset.py`); the test set is never used. Rule text: protocol `phone_lane_ufld_student_protocol_v1.json:17`.
2. The distillation weight was chosen on seed 17 only, from {0.25, 0.5, 1.0}: best VAL F1 per weight 0.765071 (0.25, ep15), 0.764672 (0.5, ep25), 0.738043 (1.0, ep25); ties go to the smaller weight. Chosen 0.25. File: `stage2_weight_choice.json` (first line: the rule). Protocol text: `phone_lane_ufld_student_protocol_v1.json:11`.
3. Three seeds were then trained with weight 0.25. Best saved epoch per seed: seed 17 ep15 (0.765071), seed 29 ep15 (0.764424), seed 43 ep20 (0.768571). The deployed model is seed 43, ep20, the highest of the three. File: `ufldv2s800_student_export_report.json`, key `selection` (`per_seed`, `deployed`), `checkpoint` `.../stage2_l0.25_seed43/ep20.pth`, sha256 `7236b11d...4dfc`.
   The rule that picks the best seed out of the three is not written in the protocol. It is visible only as the result recorded in `selection.deployed`. The seed 43 ep20 number is the best of 18 (seed x epoch) VAL values, so it is slightly optimistic as a VAL estimate. The test set was not used (`"test_used": false` in the export report).
4. Gate: VAL full F1 >= 0.755368, defined as the CLRNet VAL F1 0.805368 minus 0.05 (`phone_lane_ufld_student_protocol_v1.json:20`; the same number in `E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json:83`). The registered G2' is the mean of 3 seeds.

Results for the deployed checkpoint (CULane VAL, 9,675 images, F1 at IoU 0.5):

| Evaluation | VAL full F1 | VAL curve F1 | File |
|---|---|---|---|
| PyTorch checkpoint, epoch 20 | 0.768571 | 0.629841 | `results/stage2_l0.25_seed43_ep20.json` |
| TFLite fp16 (app path) | 0.768669 | 0.629841 | `ufldv2s800_student_app_val_fp16.json` |

QDQ export for the HTP: activations u16, weights u8 per channel (not 16-bit weights), 300 CULane train images for calibration, from the seed 43 ep20 ONNX. VAL F1 on ORT CPU 0.768517, HTP p50 about 19 ms. Source: `E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json:241-277`. The QDQ ONNX itself and its VAL files are in `D:/FA26AI71_lane_student/qdq_val/` and are not copied.

## Files in this folder

| File | Content |
|---|---|
| `args_stage2_l0.25_seed43.json` | Arguments of the deployed run (copy of `D:/FA26AI71_lane_student/stage2_l0.25_seed43/args.json`) |
| `teacher_train_meta.json` | Teacher model, sha256, input size, image list of the teacher predictions |
| `stage2_weight_choice.json` | Choice of the distillation weight on seed 17 |
| `results/stage2_l0.25_seed43_ep{05,10,15,20,25,30}.json` | VAL F1 (full and curve subset) of every saved epoch of the deployed run. These are the only per-epoch validation numbers; the training loop itself has no validation |
| `ufldv2s800_student_export_report.json` | Per-seed selection, checkpoint sha256, ONNX and TFLite sha256 |
| `ufldv2s800_student_app_val_fp16.json` | VAL F1 of the fp16 TFLite on the app decoder path (full, curve, straight) |

## NOT copied: the per-iteration training log

`D:/FA26AI71_lane_student/stage2_l0.25_seed43.train.log` exists (stdout of `train_ufldv2_student.py`, one line every 100 iterations: `ep E it I/83310 loss L loc A ex B kd C s/it`; about 835 lines). It was not copied because this task allowed no shell command, and retyping 835 lines would risk transcription errors. To add it, copy it unchanged into this folder and run

```
python ../to_csv.py stage2_l0.25_seed43.train.log --student-results results --prefix stage2_l0.25_seed43 -o train_curve.csv
```

The seed 17 and seed 29 logs and results of the same stage are next to it in `D:/FA26AI71_lane_student/` (`stage2_l0.25_seed{17,29}.train.log`, `results/stage2_l0.25_seed{17,29}_ep*.json`). The stage 1 runs (no distillation, `stage1_seed*`) and the weight-search runs (`stage2_l0.5_seed17`, `stage2_l1.0_seed17`) are there too. `stage2_l1.0_seed17_aborted_diskfull_20261108.train.log` is an aborted first attempt (disk full); the finished run replaced it.

## Searched

`E:/wt_app_test/scripts/lane/` (code only, no logs), `D:/FA26AI71_lane_student/` (logs, args, results, exports), `D:/FA26AI71_lane_phone/` (phone benchmarks, CLRNet split, not student training), `E:/wt_lane_student/scripts/lane/` (training script).
