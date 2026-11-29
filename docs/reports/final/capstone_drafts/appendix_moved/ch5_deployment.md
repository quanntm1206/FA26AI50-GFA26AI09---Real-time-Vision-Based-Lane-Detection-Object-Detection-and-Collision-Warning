# Appendix C (moved from Chapter 5): deployment tables

## C.5.1 LiteRT runtime spike settings on the A73

Table C.5.1. How does the LiteRT setting change the p50 per call on the A73 (LiteRT 2.3.2, detector input 544×960)?

| Setting | Detector YOLO11n (ms) | Lane student (ms) |
|---|---|---|
| GPU, fp16 | 28.5 | 33.0 |
| GPU, default | 28.7 | n/a |
| GPU, fp16 with fp32 accumulation | 42.5 | 66.1 |
| GPU, fp32 | 60.5 | 43.4 |
| `npu` setting | 309.0 | 533.2 |
| Earlier LiteRT 1.4.2 bench, GPU (copies included) | 54.3 (tuned GPU) | 80.7 (fp16) |

Source: [src: docs/reports/app/app_fps_protocol_v1.json#amendment_1c.spike_6_litert2]. The spike timed `run()` only, with the input written once and the output not read back; its verdict was "not decided", so the table compares settings inside one spike and gives no app latency.

## C.5.2 What each detector latency figure times

Table C.5.2. Which operation does each detector latency figure measure?

| Figure | What is timed | Value (p50) |
|---|---|---|
| In-app `det_ms`, D-b | detector stage inside the running app | 63.75 ms |
| LiteRT 1.4.2 bench, tuned GPU | inference with copies | 54.3 ms |
| LiteRT 2.3.2 spike, GPU fp16 | `run()` only | 28.5 ms |
| PC forward pass, D1 teacher | PyTorch forward on the PC | 7.03 ms |

Source: rows 2-3 [src: docs/reports/app/app_fps_protocol_v1.json#amendment_1c.spike_6_litert2]; rows 1 and 4 [src: offrepo:report_1117]. The four figures are not one measurement and must not be compared.

## C.5.3 Detector and lane file sizes

The D-d TFLite fp16 file (`yolo11n_e5_544x960_fp16_dd.tflite`) is 5,397,928 bytes and the D-b file is 5,397,929 bytes. The lane QDQ file (`ufldv2s800_student_a13d2_qdq_u16_pc.onnx`) is 27,916,776 bytes. The int8 CLRNet file (`clrnet-r18.int8.backbone_neck.onnx`, 13,596,685 bytes) remains an app asset outside the default chain. [src: offrepo:app_build_assets]

## C.5.4 Runs behind each measurement

Table C.5.3. How many runs stand behind each deployment measurement?

| Measurement | Runs |
|---|---|
| FPS campaign, per variant (F0-F13) | 3 valid runs of 1200 s; F11U 1 run |
| FPS campaign, all valid runs | 40 (28 in the first campaign, plus 6 in amendment 2 and 6 in amendment 3) |
| Hot-phone ABBA (amendment 18) | 4 runs of 20 min (A1, B1, B2, A2) |
| Cool-phone ABBA G1 (default) | 2 runs (A1, A2) |
| OURS against NAIVE (amendment 74) | 6 runs per arm, 6 segments |
| Lyne-ADAS phone run (amendment 75) | 6 runs, same segments |
| CLRNet int8 on the A73 | 6 runs, 3 pairs, 300 timed images and 30 warm-up each |
| KITTI replay, PC-to-phone ladder | 1 run per rung, 16 clips |

Source: [src: docs/reports/app/app_fps_v1.json#n_valid] [src: docs/reports/app/final_kpi_v1.md#L31] [src: docs/reports/app/thermal_fps_v18.md#L7-L11] [src: docs/reports/final_RP_data/a74_runtime/runtime_74.json#OURS.runs] [src: docs/reports/app/pc_phone_ladder_v27.md#L22].

## C.5.5 Time at each thermal status, hot-phone ABBA

Table C.5.4. How is the time of each hot-phone run shared between thermal statuses, and what frame rate does each status give?

| Run | NONE (share / Hz) | LIGHT | MODERATE (cap p50 in brackets) | SEVERE (cap p50) |
|---|---|---|---|---|
| A1 (default) | 0.14 / 13.7 | 0.23 / 11.9 | 0.62 / 8.1 (12) | none |
| A2 (default) | 0.09 / 13.4 | 0.13 / 12.4 | 0.78 / 5.2 (5) | none |
| B1 (app_v10) | 0.11 / 13.7 | 0.23 / 12.2 | 0.57 / 8.3 (10) | 0.10 / 2.4 (2.5) |
| B2 (app_v10) | 0.07 / 13.2 | 0.14 / 12.3 | 0.33 / 8.6 (10) | 0.47 / 2.7 (2.5) |

Source: [src: docs/reports/app/thermal_fps_v18.md#L28-L31].

## C.5.6 Ladder v27: each rung swaps one part towards the phone

Table C.5.5. What does each rung of the v27 ladder (16 KITTI clips, on40 gate, scorer `pc_ttc_kitti.py`) change?

| Rung | What changes | Precision | Recall | False warnings per min | Missed events |
|---|---|---|---|---|---|
| L0 | PC: D1 at 960, ByteTrack, EKF-h, GeoCorridor | 0.717 | 0.743 | 0.935 | 0 of 10 |
| L1 | L0 with the phone detector D-d (Ultralytics, 960) | 0.695 | 0.817 | 1.403 | 1 of 10 |
| L2 | phone app with geo_hold lead | 0.583 | 0.827 | 1.637 | 1 of 10 |
| L3 | phone default (app lead) | 0.510 | 0.709 | 1.637 | 2 of 10 |

Source: [src: docs/reports/app/pc_phone_ladder_v27.md#L13-L16]. The v28 attribution of Section 5.3 replays the app's own warning logic and gives a different value for the same PC rungs (0.585 against 0.935 for the D1 baseline), because the scorer differs; the rows with the phone's own detections agree (1.637). Both ladders are single runs without a gate.
