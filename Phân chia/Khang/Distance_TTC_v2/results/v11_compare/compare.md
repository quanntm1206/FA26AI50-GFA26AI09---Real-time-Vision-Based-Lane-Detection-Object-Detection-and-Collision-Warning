# So sánh v11 với các paper

## Bảng 1. Ước lượng khoảng cách, KITTI 3DOP val, lớp Car, box GT
GT = định nghĩa của DistFormer (df_exact). n = 14294 xe. CI95 bootstrap theo cụm ảnh (dHash), 2000 lần.

| Phương pháp | AbsRel (%) ↓ | CI95 AbsRel | SqRel ↓ | RMSE (m) ↓ | δ<1.25 (%) ↑ |
|---|---|---|---|---|---|
| DisNet (re-run by DistFormer) [paper] | 26.49 | – | – | 6.17 | 70.21 |
| Zhu & Fang, enhanced (re-run by DistFormer) [paper] | 16.10 | – | – | 3.58 | 84.80 |
| DistFormer (+MoM) [paper] | 9.97 | – | 0.22 | 2.11 | 94.32 |
| B1 (class-height prior) [ours] | 16.37 | [14.65, 18.69] | 0.65 | 3.19 | 86.97 |
| V2-M (near-face prior) [ours] | 15.79 | [13.99, 18.21] | 0.63 | 3.00 | 88.81 |
| B2e (DisNet-style MLP, ours) [ours] | 15.88 | [14.13, 18.22] | 0.60 | 3.11 | 88.13 |
| FUc (prior + ground plane) [ours] | 16.39 | [14.55, 18.82] | 0.66 | 3.23 | 88.06 |
| FUc+R geometry-only (ablation) [ours] | 10.96 | [9.95, 12.41] | 0.30 | 2.61 | 92.04 |
| FUc+R single seed 17 [ours] | 9.15 | [8.53, 10.03] | 0.23 | 2.50 | 93.90 |
| FUc+R seed 17, ONNX int8 [ours] | 9.35 | [8.66, 10.31] | 0.24 | 2.50 | 93.97 |
| **FUc+R (3-seed ensemble)** [ours] | 8.93 | [8.23, 9.90] | 0.22 | 2.38 | 94.36 |

## Bảng 2. AbsRel (%) theo lớp, box GT
“3 lớp” = Car/Ped/Cyc (theo chữ của paper, n = 17465); “All” = mọi lớp có prior (mặc định code tác giả, bỏ Misc/Person_sitting, n = 19907).

| Phương pháp | Car | Pedestrian | Cyclist | 3 lớp | All |
|---|---|---|---|---|---|
| DisNet (re-run by DistFormer) [paper] | 26.49 | 7.69 | 12.13 | – | 25.30 |
| Zhu & Fang, enhanced (re-run by DistFormer) [paper] | 16.10 | – | – | – | – |
| DistFormer (+MoM) [paper] | 9.97 | 5.67 | 8.01 | – | 10.39 |
| B1 (class-height prior) [ours] | 16.37 | 7.23 | 8.62 | 14.78 | 16.21 |
| V2-M (near-face prior) [ours] | 15.79 | 6.71 | 8.76 | 14.25 | 16.04 |
| B2e (DisNet-style MLP, ours) [ours] | 15.88 | 7.10 | 9.68 | 14.42 | 16.54 |
| FUc (prior + ground plane) [ours] | 16.39 | 8.69 | 9.47 | 15.03 | 16.49 |
| FUc+R geometry-only (ablation) [ours] | 10.96 | 7.50 | 6.39 | 10.28 | 11.26 |
| FUc+R single seed 17 [ours] | 9.15 | 8.05 | 6.85 | 8.89 | 9.96 |
| **FUc+R (3-seed ensemble)** [ours] | 8.93 | 7.51 | 6.72 | 8.63 | 9.59 |

## Bảng 3. Khoảng cách với box YOLOv10s (điều kiện triển khai, paper không báo)
Chỉ object được YOLO khớp: Car n = 12894, All n = 16535.

| Phương pháp | Car AbsRel (%) | CI95 | All AbsRel (%) | CI95 | All δ<1.25 (%) |
|---|---|---|---|---|---|
| B1 (class-height prior) | 16.42 | [14.63, 18.94] | 17.57 | [15.96, 19.70] | 83.18 |
| V2-M (near-face prior) | 16.29 | [14.42, 18.90] | 18.06 | [16.34, 20.37] | 84.37 |
| B2e (DisNet-style MLP, ours) | 16.18 | [14.38, 18.66] | 17.47 | [15.73, 19.72] | 87.94 |
| FUc (prior + ground plane) | 16.34 | [14.48, 18.94] | 17.71 | [15.97, 20.02] | 84.74 |
| FUc+R geometry-only (ablation) | 11.67 | [10.56, 13.21] | 12.86 | [11.79, 14.28] | 89.14 |
| FUc+R single seed 17 | 9.79 | [8.97, 11.11] | 11.17 | [10.21, 12.50] | 90.91 |
| **FUc+R (3-seed ensemble)** | 9.50 | [8.75, 10.69] | 10.83 | [9.95, 12.02] | 91.30 |

## Bảng 4. TTC ở mức pixel, KITTI Scene Flow K-40, MiD (×1e4) ↓

| Phương pháp | Paper | Nhóm chạy lại | Ghi chú |
|---|---|---|---|
| Yang & Ramanan (CVPR'20) | 75.0 | 73.6 | checkpoint công khai exp-kitti-train |
| TPCV (CVPR'23) | 42.84 | 39.29 | checkpoint công khai cscv_kitti_42.08 |
| TPCV fine-tune lại, bỏ 18 scene trùng B1 (ours v11) | – | 44.44 | 18k step (paper 60k), init Demo.pth |
| ScaleFlow++ (arXiv'24) | 38.44 | – | checkpoint KITTI không công khai |

## Bảng 5. TTC ở mức object, K-40, MiD (×1e4) ↓ (paper không báo mức object)
“Sạch” = object không trùng ảnh train của head (n = 37/86).

| Phương pháp | Tất cả (n=86) | Sạch (n=37) |
|---|---|---|
| TPCV gốc, mask | 59.4 | 69.7 |
| TPCV gốc, box | 71.5 | 92.2 |
| TPCV v11, mask | 65.9 | – |
| TPCV v11, box | 76.9 | – |
| Tỉ lệ box (robust) | 82.8 | 73.5 |
| Tỉ lệ depth FUc | 102.5 | 117.2 |
| Tỉ lệ depth FUc+R | 205.9 | 241.3 |

## Bảng 6. TTC trên chuỗi KITTI Tracking (B1-eval, 8 chuỗi, YOLO track), MiD (×1e4) ↓
Benchmark nội bộ, paper không có. B1-eval đã dùng nhiều lần nên chỉ mang tính mô tả.

| Phương pháp | MiD | MiD bin 0–3 s | Báo sai/giờ | Sự kiện bắt được |
|---|---|---|---|---|
| Tỉ lệ box (P0) | 156.8 | 198.0 | 253.1 | 3/3 |
| LS5 (cũ) | 119.4 | 157.7 | 89.3 | 3/3 |
| **EKF-h (mặc định)** | 94.7 | 139.8 | 44.7 | 2/3 |
| OX-M | 89.6 | 118.8 | 104.2 | 3/3 |
| OX-P (TPCV gốc) | 80.6 | 100.0 | 14.9 | 2/3 |
| OX-MP | 75.3 | 96.7 | 104.2 | 3/3 |
| OX-P-v11 | 78.0 | 99.0 | 0.0 | 2/3 |
| TPCV raw (gốc) | 70.3 | 77.1 | 14.9 | 2/3 |
| DepthEKF (v11) | 131.0 | 218.9 | 59.6 | 3/3 |
| HybridEKF (v11) | 91.6 | 137.1 | 29.8 | 2/3 |

Phần không trùng dữ liệu train của head: DepthEKF − EKF-h = +29.0 [+17.0, +41.3]; HybridEKF − EKF-h = -2.6 [-5.3, -0.3].

## Bảng 7. Chi phí suy luận trên CPU PC (ms/crop, mean / p95)

| Model (tflite_* = chỉ backbone) | 1 thread | 2 thread | 4 thread |
|---|---|---|---|
| onnx_final_s17_fp32_full_head | 1.28 / 1.39 | 0.87 / 1.25 | 0.55 / 0.67 |
| onnx_final_s17_int8_full_head | 0.70 / 0.84 | 0.57 / 0.69 | 0.46 / 0.50 |
| tflite_dyn8 | 2.43 / 2.70 | 2.51 / 7.56 | 16.62 / 58.59 |
| tflite_fp16 | 1.98 / 2.32 | 1.15 / 1.36 | 1.11 / 1.66 |
| tflite_fp32 | 2.49 / 3.00 | 1.25 / 1.57 | 1.06 / 1.46 |
| tflite_int8 | 0.75 / 0.85 | 0.48 / 0.60 | 0.45 / 0.75 |

Đường đầy đủ mỗi detection (crop + FUc + head int8 + EKF): 1.25 ms (p95 1.63). TFLite int8 − ONNX fp32 AbsRel = +0.002996 (gate ≤ 0.003).

## Nguồn

- `step2`: `D:\FPTUNIVERSITY\Do_an\Distance_TTC_v2\outputs\20261112T152726Z_v11_step2\results.json` (sha256 `344fca27baee…`)
- `ttc_depth`: `D:\FPTUNIVERSITY\Do_an\Distance_TTC_v2\outputs\20261112T182351Z_v11_ttc_depth\results.json` (sha256 `6eb83d53ffe8…`)
- `tflite`: `D:\FPTUNIVERSITY\Do_an\Distance_TTC_v2\outputs\20261113_v11_tflite\results.json` (sha256 `5bafa960bea5…`)
- `yr_k40`: `D:\FPTUNIVERSITY\Do_an\Distance_TTC_v2\results\20261110T101722Z_exp_p3_kitti_sf15\summary.json` (sha256 `8acd9ed43c88…`)
- `paper`: `D:\FPTUNIVERSITY\Do_an\Distance_TTC_v2\protocols\paper_numbers_v11.json` (sha256 `995f09f1e10b…`)
- `tpcv_k40`: `D:\adas\dtt_v11_tpcv\results\v11_tpcv\v11_tpcv_k40.json` (sha256 `75957505546e…`)
- `tpcv_b1`: `D:\adas\dtt_v11_tpcv\results\v11_tpcv\v11_b1_descriptive.json` (sha256 `2ab5f62fbbc3…`)
