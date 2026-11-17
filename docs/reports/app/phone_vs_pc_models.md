# Phone vs PC models: size, compute, accuracy, latency

Phone numbers are from the F13 runs on the A73 (about 14 FPS). PC numbers are from the best PC model of each part.
Size is bytes / 1e6. Parameters of the phone detector are counted on the best.pt it was exported from. PC latency is the network forward only (random input, batch 1, no pre/post-processing).
GPU for PC latency: not measured. Latency cells read p50 / p95 in ms.

## Object detection

Accuracy metric: mAP50 vs GT, BDD100K val 10,000 images, 7 classes, IoU 0.5 (higher is better).

| model | role | arch | input HxW | precision | backend | params | GFLOPs | size MB | PC ms | A73 ms | accuracy |
|---|---|---|---|---|---|---|---|---|---|---|---|
| object_d1_pc | pc_best | YOLOv8s ft960 (from README.md; the script records arch_detected from the checkpoint) | 960x960 | pt checkpoint, fp32 on the PC | PyTorch CUDA (WSL, RTX GPU) | 11.14 M | 64.49 | 22.5 | not measured | n/a | mAP50 0.607 (0.594 to 0.622) |
| object_e5_db_phone | phone_default | YOLO11n (D-b/result.json: model yolo11n.pt) | 544x960 | fp16 TFLite | LiteRT GPU delegate (tuned) on the A73 | 2.59 M | 8.30 | 5.4 | not measured | 63.7 / 71.7 | mAP50 0.563 (0.550 to 0.578) |

object_e5_db_phone (phone_default) against object_d1_pc:
- Ratios PC / phone: parameters 4.3, GFLOPs 7.8, size 4.2, latency not measured. A ratio above 1 means the phone model is smaller; for latency it means the PC is slower.
- mAP50 delta (phone minus PC): -4.4 points, 95% CI -6.4 to -2.5 (phone worse).
- mAP50-95 delta (phone minus PC): -3.8 points (no CI in source). The two values come from separate ultralytics val runs.
- A73 clip, mAP50 vs teacher pseudo-GT, A73 clip (fidelity, not accuracy): mean 0.420 over 3 runs (min 0.383, max 0.479). Descriptive only.
- object_e5_db_phone: mAP50 vs teacher pseudo-GT (conf >= 0.5), BDD val: mAP50 0.859 (0.847 to 0.873).

## Lane detection

Accuracy metric: agree rate vs the CLRNet teacher, CULane VAL (G3_frame); the teacher is 1.0 by definition (higher is better).

| model | role | arch | input HxW | precision | backend | params | GFLOPs | size MB | PC ms | A73 ms | accuracy |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lane_clrnet_r18_pc | pc_best | CLRNet-R18 | 320x800 | onnx fp32 | onnxruntime on the PC (CUDA provider if available, else CPU) | 11.79 M | not measured | 47.4 | not measured | n/a | agree 1.000 (1.000 to 1.000) |
| lane_ufldv2_student_htp | phone_default | UFLDv2 student (row-anchor, 100 grid cells) | 320x800 | QDQ: u16 activations, u8 per-channel weights | QNN HTP (Hexagon) on the A73 | 27.41 M | not measured | 27.9 | not measured | 23.1 / 25.3 | not measured |
| lane_clrnet_rfs_phone | phone_other | CLRNet-R18, curve repeat-factor-sampling weights (seed 29) | 320x800 | onnx fp32 | onnxruntime CPU, xnnpack4 threads, on the A73 | 11.79 M | not measured | 47.4 | not measured | not measured | not measured |

lane_ufldv2_student_htp (phone_default) against lane_clrnet_r18_pc:
- Ratios PC / phone: parameters 0.4, GFLOPs not measured, size 1.7, latency not measured. A ratio above 1 means the phone model is smaller; for latency it means the PC is slower.
- agree delta on CULane VAL (phone minus PC): not measured (/mnt/e/week_runs/eval/lane_layer_a.json not found (scripts/eval/lane_layer_a.py writes it; it needs the CLRNet VAL predictions)).
- agree delta, fidelity to the PC teacher on A73 (phone minus PC; the PC teacher agrees with itself at 1.0 by definition, so the delta is the phone's agree rate minus 1.0): -15.7 points, 95% CI -22.5 to -8.8 (phone worse).
- A73 clip, G3_frame agree rate vs the CLRNet teacher on the PC, A73 clip (descriptive; the CI of each run is in a73_primary): mean 0.843 over 3 runs (min 0.838, max 0.847). Descriptive only.
lane_clrnet_rfs_phone (phone_other) against lane_clrnet_r18_pc:
- Ratios PC / phone: parameters 1.0, GFLOPs not measured, size 1.0, latency not measured. A ratio above 1 means the phone model is smaller; for latency it means the PC is slower.
- agree delta on CULane VAL (phone minus PC): not measured (no eval json for this model in the listed inputs (lane_layer_a.json scores the student only)).
- agree delta, fidelity to the PC teacher on A73 (phone minus PC; the PC teacher agrees with itself at 1.0 by definition, so the delta is the phone's agree rate minus 1.0): not measured.

## Range estimation

Accuracy metric: AbsRel vs GT, KITTI Tracking replay, 16 sequences (lower is better).

| model | role | arch | input HxW | precision | backend | params | GFLOPs | size MB | PC ms | A73 ms | accuracy |
|---|---|---|---|---|---|---|---|---|---|---|---|
| range_fuc_pc | pc_best | FUc: V2-M height prior fused with a self-calibrated ground-plane cue (online log fusion) | geometry | float64 arithmetic | geometry only; Kotlin port in RangeEstimators.kt, Python reference adas.range_fusion | 0 | 0 | n/a | not measured | n/a | AbsRel 0.079 (0.069 to 0.094) |
| range_v2m_phone | phone_other | V2-M: Z = fy * H_near[class] / box height | geometry | float64 arithmetic | Kotlin on the phone CPU (opt-in range=v2m) | 0 | 0 | n/a | not measured | not measured | AbsRel 0.090 (0.081 to 0.101) |
| range_app_phone | phone_default | app estimator RangeSizePrior: class height prior, pinhole range minus 1.6 m bumper | geometry | float64 arithmetic | Kotlin on the phone CPU (default range=app) | 0 | 0 | n/a | not measured | not measured | AbsRel 0.100 (0.088 to 0.111) |

range_v2m_phone (phone_other) against range_fuc_pc:
- Ratios PC / phone: parameters n/a, GFLOPs n/a, size not measured, latency not measured. A ratio above 1 means the phone model is smaller; for latency it means the PC is slower.
- AbsRel delta (phone minus PC): no clear difference (delta +1.0 points, 95% CI -0.6 to +2.7).
range_app_phone (phone_default) against range_fuc_pc:
- Ratios PC / phone: parameters n/a, GFLOPs n/a, size not measured, latency not measured. A ratio above 1 means the phone model is smaller; for latency it means the PC is slower.
- AbsRel delta (phone minus PC): +2.1 points, 95% CI +0.3 to +3.8 (phone worse).
- A73 clip, AbsRel vs FUc on the teacher boxes, A73 clip (fidelity, not accuracy): mean 0.100 over 3 runs (min 0.100, max 0.101). Descriptive only.
- range_v2m_phone: AbsRel vs FUc, KITTI Tracking replay: AbsRel 0.030 (0.025 to 0.035).
- range_app_phone: AbsRel vs FUc, KITTI Tracking replay: AbsRel 0.050 (0.046 to 0.053).

## Phone system numbers

- F13 FPS, minutes 0-5 (mean of runs): 14.44
- F13 warn rate, minutes 5-20 (mean of runs): 12.17
- F13 detection rate, minutes 5-20 (mean of runs): 6.77

## Summary

1. Object: to reach ~14 FPS on the A73 the phone model (object_e5_db_phone) is 4.3 times smaller in parameters and 7.8 times fewer GFLOPs and loses 4.4 mAP50 points; mAP50-95 is 3.8 points lower (separate ultralytics val runs, no CI).
2. Lane: to reach ~14 FPS on the A73 the phone model (lane_ufldv2_student_htp) is 2.3 times larger in parameters and lower by an unmeasured factor in GFLOPs and has an unmeasured agree loss on CULane VAL and loses 15.7 agree points on the A73 clip (fidelity to the PC teacher on A73).
3. Range: FUc, V2-M and the app estimator (range_app_phone) are geometric with no learned weights, so there are no parameters or GFLOPs to cut; against FUc the app estimator loses 2.1 AbsRel points on KITTI Tracking.
4. Latency: on the A73 the detector takes p50 63.7 ms and lane inference p50 23.1 ms; the PC teacher forward takes p50 not measured ms; the phone runs 14.44 FPS over minutes 0-5 with a warn rate (minutes 5-20) of 12.17.
5. Caveats: delta CIs combine the two source CIs and are conservative; the A73 clip has no labels, so its numbers are fidelity to the teacher, not accuracy; 30 items are not measured and each has its reason below.

## Not measured

- object_d1_pc.latency_pc.p50: run with --measure-pc (WSL python with CUDA)
- object_d1_pc.latency_pc.p95: run with --measure-pc (WSL python with CUDA)
- object_e5_db_phone.latency_pc.p50: run with --measure-pc (WSL python with CUDA)
- object_e5_db_phone.latency_pc.p95: run with --measure-pc (WSL python with CUDA)
- lane_clrnet_r18_pc.gflops: onnx: GFLOPs not measured (no profiler in this script)
- lane_clrnet_r18_pc.latency_pc.p50: run with --measure-pc (WSL python with CUDA)
- lane_clrnet_r18_pc.latency_pc.p95: run with --measure-pc (WSL python with CUDA)
- lane_ufldv2_student_htp.gflops: onnx: GFLOPs not measured (no profiler in this script)
- lane_ufldv2_student_htp.latency_pc.p50: run with --measure-pc (WSL python with CUDA)
- lane_ufldv2_student_htp.latency_pc.p95: run with --measure-pc (WSL python with CUDA)
- lane_ufldv2_student_htp.accuracy.primary: /mnt/e/week_runs/eval/lane_layer_a.json not found (scripts/eval/lane_layer_a.py writes it; it needs the CLRNet VAL predictions)
- lane_clrnet_rfs_phone.gflops: onnx: GFLOPs not measured (no profiler in this script)
- lane_clrnet_rfs_phone.latency_pc.p50: run with --measure-pc (WSL python with CUDA)
- lane_clrnet_rfs_phone.latency_pc.p95: run with --measure-pc (WSL python with CUDA)
- lane_clrnet_rfs_phone.latency_phone.p50: no F13 run used this model (F13 lane_model is ufldv2s800_htp)
- lane_clrnet_rfs_phone.latency_phone.p95: no F13 run used this model (F13 lane_model is ufldv2s800_htp)
- lane_clrnet_rfs_phone.accuracy.primary: no eval json for this model in the listed inputs (lane_layer_a.json scores the student only)
- range_fuc_pc.latency_pc.p50: run with --measure-pc (WSL python with CUDA)
- range_fuc_pc.latency_pc.p95: run with --measure-pc (WSL python with CUDA)
- range_v2m_phone.latency_pc.p50: run with --measure-pc (WSL python with CUDA)
- range_v2m_phone.latency_pc.p95: run with --measure-pc (WSL python with CUDA)
- range_v2m_phone.latency_phone.p50: no per-estimator timer in metrics.csv; a few arithmetic operations per box
- range_v2m_phone.latency_phone.p95: no per-estimator timer in metrics.csv; a few arithmetic operations per box
- range_v2m_phone.accuracy.a73.missing: /mnt/e/week_runs/eval/a73/mainF13_r1/range_v2m.json: abs_rel missing
- range_v2m_phone.accuracy.a73.missing: /mnt/e/week_runs/eval/a73/mainF13_r2/range_v2m.json: abs_rel missing
- range_v2m_phone.accuracy.a73.missing: /mnt/e/week_runs/eval/a73/mainF13_r3/range_v2m.json: abs_rel missing
- range_app_phone.latency_pc.p50: run with --measure-pc (WSL python with CUDA)
- range_app_phone.latency_pc.p95: run with --measure-pc (WSL python with CUDA)
- range_app_phone.latency_phone.p50: no per-estimator timer in metrics.csv; a few arithmetic operations per box
- range_app_phone.latency_phone.p95: no per-estimator timer in metrics.csv; a few arithmetic operations per box

## Sources

- object_d1_pc: `D:/FA26AI71_d4/d1_rfs_best.pt`; sha256 f5d7772fcc0bdfa5478bab06559321322dd8b6ed3ffb192b44b8586499178f89 (matches the registry). docs/reports/app/phone_vs_teacher_v1.json teachers.object (sha256, 7 classes, imgsz 960); D:/FA26AI71_d4/out/E5_m1quan-5060ti_20261101/d1_sanity.json (mAP50 0.6303 / mAP50-95 0.3797); README.md (YOLOv8s ft960)
- object_e5_db_phone: `D:/FA26AI71_d4/out/E5_m1quan-5060ti_20261101/D-b/D-b_544x960_float16.tflite`; sha256 a476d2fb7f3d2dfd4122b42ab7cc14390bcc876facdff3660857e2d07928eae1 (DIFFERS from the registry). E:/adastest_data/runs/main/P/mainF13_r1/run.json (model_sha256.detector, det_model yolo11n_tflite_544x960, detector_backend litert_gpu_delegate_tuned_544x960); D:/FA26AI71_d4/out/E5_m1quan-5060ti_20261101/D-b/result.json (best_pt_sha256 b2c23cfdbb960baa8d9d24853d54056e9bc5f26afb52393bda832e049d21be9e, params 2591790); metrics.csv column det_ms
- lane_clrnet_r18_pc: `E:/adastest_data/models/models/clrnet-r18.onnx`; sha256 a6f17c53c9da9046323502399e3b6f126623f724295f3fdca4c0c05d68c9f2d4 (matches the registry). docs/reports/app/phone_vs_teacher_v1.json teachers.lane; apps/android/app/src/proto/java/com/fa26ai71/adas/proto/LaneVariants.kt (clrnet800: models/clrnet-r18.onnx, sha256, 800x320)
- lane_ufldv2_student_htp: `E:/adastest_data/models/student_qdq/ufldv2s800_student_qdq_u16_pc.onnx`; sha256 9028e7c522316cbd58f6c064d02c88a198a736ce3201028c1cccb0244a7a5c5b (matches the registry). E:/adastest_data/models/student_qdq/export_qdq_u16_pc.json (sha256, u16 activations, u8 weights); E:/adastest_data/runs/main/P/mainF13_r1/run.json and summary.json (lane_model ufldv2s800_htp, lane_backend htp); LaneVariants.kt (ufldv2s800_htp, studentGrid 100, qnn); metrics.csv column lane_infer_ms. Parameters count includes quantization scales and zero points.
- lane_clrnet_rfs_phone: `E:/adastest_data/models/clrnet-r18-rfs-s29.onnx`; sha256 0885f6e3384ff6d9b48675baee8b462085edfdf17e7d4984f022ee88ad343ab4 (matches the registry). apps/android/app/src/proto/java/com/fa26ai71/adas/proto/LaneVariants.kt (clrnet800_rfs: models/clrnet-r18-rfs-s29.onnx, sha256, 800x320; LANE_THREADS_DEFAULT xnnpack4). PROTO_LANE_DEFAULT in that file is clrnet800_rfs, but the F13 runs (about 14 FPS) use ufldv2s800_htp, so the student is the phone_default row here.
- range_fuc_pc: `apps/android/app/src/proto/java/com/fa26ai71/adas/proto/depth/RangeEstimators.kt`; sha256 4a398762a03055c6cc995478b9325c0fc2a3369c102077f476969b10e89b3d4c (no expected value). RangeEstimators.kt (class RangeFuc, RangeV2M); docs/reports/app/phone_vs_teacher_v1.json teachers.range; E:/week_runs/eval/kitti_layer_a.json ranges.fuc
- range_v2m_phone: `apps/android/app/src/proto/java/com/fa26ai71/adas/proto/depth/RangeEstimators.kt`; sha256 4a398762a03055c6cc995478b9325c0fc2a3369c102077f476969b10e89b3d4c (no expected value). RangeEstimators.kt (class RangeV2M); RunConfig.kt (range v2m); E:/week_runs/eval/kitti_layer_a.json ranges.v2m
- range_app_phone: `apps/android/app/src/proto/java/com/fa26ai71/adas/proto/RangeSizePrior.kt`; sha256 7f7ab4bd2eb5874832055437eeddb6f905e47559b5b906015c88e744d04f0747 (no expected value). RangeSizePrior.kt (rangeFromHeight); RunConfig.kt (range app default); E:/adastest_data/runs/main/P/mainF13_r1/run.json (run_config.range app); E:/week_runs/eval/kitti_layer_a.json ranges.app

Chart: phone_vs_pc_models.png (accuracy vs latency per part, marker size = parameters).
