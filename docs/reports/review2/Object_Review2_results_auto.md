# Phụ lục tự động — Object Review 2

Sinh lúc 2026-10-23 20:52 bởi `review2_autoreport.py` từ các file kết quả; không có số gõ tay.

## R2 — YOLOv8s baseline, 3 seed (BDD100K val, mAP50-95 @640, cùng recipe protocol)

| Seed | mAP50-95 |
|---|---|
| 17 | 0.3000 |
| 29 | 0.2990 |
| 43 | 0.2976 |

**mean ± std = 0.2989 ± 0.0012** (n = 3)

Nguồn: `D:\FA26AI71_d4\results_seeds\result_yolov8s_seed*.json` (seed 17: protocol result)

## D4 — kết luận 2 fold (luật chốt trước)

| | test fold A | test fold B |
|---|---|---|
| D4 mask-on − (D1 + remap) | +0.0009, CI [-0.0229, +0.0250] | +0.0339, CI [+0.0156, +0.0523] |
| mask-on − mask-off | +0.0607, CI [+0.0496, +0.0721] | +0.0720, CI [+0.0604, +0.0835] |

accept = **False**, BDD guard = True

## D4.2 — ngưỡng car 0.15 (lớp khác 0.25), áp cho cả D4 và D1; luật: fold A CI > 0

- fold A (**quyết định**): D4.2 AP 0.6172 vs D1.2 0.6829; Δ -0.0657, CI [-0.0925, -0.0392]; box chưa duyệt D4.2 [1, 0, 0] / D1.2 [0]; accept = **False**
- fold B (tham khảo (fold dùng để chọn ngưỡng)): D4.2 AP 0.7147 vs D1.2 0.6760; Δ +0.0385, CI [+0.0213, +0.0559]; box chưa duyệt D4.2 [32, 50, 117] / D1.2 [265]

Box chưa duyệt bị loại khỏi phép chấm (kết quả TẠM); trang duyệt: `D:\FA26AI71_d4\eval_d42_{A,B}\pages\`.

## R9 — ablation chỉ nhãn người (không silver), test fold B

- H-only AP 0.6943
- so với D4: AP 0.6939; H-only − D4 = +0.0005, CI [-0.0095, +0.0108]
- so với D1: AP 0.6598; H-only − D1 = +0.0341, CI [+0.0194, +0.0490]

## R7 — latency D4.1 (TensorRT FP16 @960, RTX 5060 Ti)

- `trt_report.json`: `{"pt": {"mAP50-95": 0.33281857403425685, "latency_p50_ms": 5.926981015363708, "latency_p95_ms": 6.502023355278652}, "engine": {"mAP50-95": 0.3330246835985268, "latency_p50_ms": 3.8273519894573838, "latency_p95_ms": 5.809539456095081}, "delta_map": 0.00020610956426997395}`

## Failure cases — test fold A (conf ≥ 0.25, toàn bộ box)

| Model | FP sai lớp | FP nền | FP trùng | FP lệch | FN car | FN < 25 px |
|---|---|---|---|---|---|---|
| D1 | 29 % | 48 % | 18 % | 5 % | 35 % | 34 % |
| D4 s17 | 17 % | 51 % | 22 % | 11 % | 41 % | 44 % |
| D4 s29 | 17 % | 52 % | 20 % | 11 % | 39 % | 44 % |
| D4 s43 | 16 % | 54 % | 20 % | 10 % | 41 % | 44 % |

Ma trận nhầm lẫn: `charts/cm_D1_A.png`, `charts/cm_D4_s17_A.png`.
