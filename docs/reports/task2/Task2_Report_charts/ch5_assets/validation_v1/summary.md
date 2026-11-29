# Module validation v1 — Lane / Object / Depth on PC and phone

_offline research analysis; not a real-vehicle safety system_

## Gates (pre-registered, validation_protocol_v1)

| gate | value | threshold | result |
|---|---|---|---|
| lane_phone_clrnet_culane_test | 0.7934 | 0.7806 | PASS |
| lane_phone_ufld_culane_test | 0.6881 | 0.6835 | PASS |
| reproduce yolov8s@640 | 0.2999 | 0.2989 ± 0.01 | PASS |
| reproduce yolov8s@960 | 0.3210 | 0.3199 ± 0.01 | PASS |
| reproduce yolov10s@640 | 0.2967 | 0.2970 ± 0.01 | PASS |
| reproduce tracking_IDF1 | 0.7166 | 0.7117 ± 0.01 | PASS |
| reproduce tracking_MOTA | 0.6391 | 0.6419 ± 0.01 | PASS |
| object int8 mAP50 ≥ fp32 − 0.03 | 0.2855 | 0.2681 | PASS |
| depth phone range ≤ PC size cue + 0.02 (KITTI g1) | 0.0474 | 0.0570 | PASS |
| DAv2 1218x364 AbsRel improvement ≥ 20 %, δ1 not worse | 0.3132 | 0.20 | GO |
| on-device parity_lane_clrnet | 0.9898 | 0.95 | PASS |
| on-device parity_lane_ufld | 0.8828 | 0.95 | FAIL |
| on-device parity_object_int8 | 0.6476 | 0.95 | FAIL |
| on-device parity_range (all boxes ≤ 1 %) | True | true | PASS |

## Lane — CULane test (official evaluator, F1@IoU0.5)

| model | phone path F1 | PC recorded | paper |
|---|---|---|---|
| CLRNet-R18 | 0.7934 | 0.7906 | 0.7958 |
| UFLD-R18 | 0.6881 | 0.6935 | 0.684 |
| LaneATT-R18 | - | 0.7491 | - |
| RESA-R50 | - | 0.7548 | - |
| LSTR | - | 0.4974 | - |
| Canny-Hough | - | 0.1192 | - |

Per scenario (phone path): arrow 0.902, crossroad 0.000, crowd 0.781, curve 0.679, highlight 0.721, night 0.747, no_line 0.515, normal 0.933, shadow 0.784
(crossroad has no GT lanes; the official evaluator only counts false positives there, so F1 is 0 by definition)

## Lane — BDD100K val (report, CULane-style F1 at 1280x720, app crop)

- clrnet: F1 0.2832 (P 0.5264, R 0.1937)
- ufld: F1 0.2082 (P 0.3473, R 0.1487)

## Object — BDD100K val 10,000 (mAP, conf 0.001)

| model | mAP50 | mAP50-95 | mAP50-95 (8 shared classes) | GPU inference ms |
|---|---|---|---|---|
| yolov8s_ft960@960 | 0.5818 | 0.3315 | 0.3304 | 5.4 |
| yolov8s_ft960a73@960 | 0.5809 | 0.3306 | 0.3292 | 6.1 |
| yolov8s@960 | 0.5682 | 0.3210 | 0.3194 | 5.4 |
| yolov8s@640 | 0.5306 | 0.2999 | 0.3017 | 1.9 |
| yolov10s@640 | 0.5225 | 0.2967 | 0.2980 | 1.9 |
| yolo11s@640 | 0.5236 | 0.2956 | 0.2967 | 1.9 |
| yolov8s_ft960a73@320(pt, phone source) | 0.3115 | 0.1694 | 0.1823 | 1.0 |
| yolov8s-seg@640(box) | 0.2400 | 0.1291 | 0.1291 | 5.1 |
| yolo11s-seg@640(box) | 0.2309 | 0.1198 | 0.1198 | 4.5 |
| phone ONNX 320 fp32 (app decode) | 0.2981 | 0.1618 | - | CPU p50 19.5 (4 thr) |
|   ↳ app operating point conf 0.30 | P 0.760 | R 0.405 | | |
| phone ONNX 320 int8 (app decode) | 0.2855 | 0.1516 | - | CPU p50 13.4 (4 thr) |
|   ↳ app operating point conf 0.30 | P 0.721 | R 0.406 | | |

KITTI Tracking cross-domain mAP50: pc_ft960a73_320pt 0.4234, pc_ft960a73_960 0.5119, pc_yolov8s_960 0.5159, phone_fp32_320 0.4099, phone_int8_320 0.3817

Tracking KITTI 0011-0020 (yolov8s@960 + BoT-SORT, filtered): IDF1 0.7166, MOTA 0.6391, ID_switches 240

## Depth / range

- KITTI full (21 seq, LiDAR GT): GO on clean test 0000-0012: all 6 gates pass (object range AbsRel p50 0.069, lead coverage 0.947, lead AbsRel p50 0.046, fused speed p95 0.59 km/h, TOO_CLOSE F1 0.834, TTC rel err p50 0.144)
- NO-GO: DAv2-metric-outdoor-small vs LiDAR (KITTI Depth val 1,000 images) AbsRel 0.189 > 0.12, delta1 0.756 < 0.85

| KITTI Object g1 GT boxes | n | AbsRel p50 | δ1 | signed log |
|---|---|---|---|---|
| phone_cam | 449 | 0.0474 | 0.996 | 0.039 |
| phone_app | 449 | 0.0586 | 0.864 | -0.054 |
| pc_size_cue | 449 | 0.0370 | 0.996 | -0.008 |
| pc_class_prior | 449 | 0.0474 | 0.996 | 0.039 |

| CARLA v5 lead 0-40 m | coverage | AbsRel p50 | signed median |
|---|---|---|---|
| pc_fused | 0.976 | 0.0506 | 0.051 |
| pc_size_cue | 0.976 | 0.0865 | 0.087 |
| phone_app | 0.976 | 0.1567 | 0.157 |
| phone_same_offset | 0.976 | 0.1554 | 0.155 |

| DAv2 box-core (KITTI Object g1) | AbsRel p50 | δ1 | latency p50 ms |
|---|---|---|---|
| 644x364 | 0.2970 | 0.392 | 10.1 |
| 1218x364 | 0.2039 | 0.661 | 14.5 |

## Phone on-device (A73, 200 images per dataset)

- culane_test: gates {"lane_clrnet": {"pass": true, "rate": 0.9897750511247444, "threshold": 0.95}, "lane_ufld": {"pass": false, "rate": 0.8827838827838828, "threshold": 0.95}, "overall": "FAIL"}
  - lane_clrnet: infer p50/p95 424.1/491.1 ms, total p50/p95 430.7/499.2 ms
  - lane_ufld: infer p50/p95 203.2/246.7 ms, total p50/p95 209.6/254.9 ms
  - thermal status histogram {"0": 45, "1": 45, "2": 110}, battery °C {"max": 36.2, "min": 36.2}
- bdd_val: gates {"object": {"pass": false, "rate": 0.6476462196861626, "threshold": 0.95}, "overall": "FAIL"}
  - object: infer p50/p95 61.0/63.1 ms, total p50/p95 63.7/67.0 ms
  - thermal status histogram {"0": 200}, battery °C {"max": 36.2, "min": 36.2}
- kitti_object: gates {"overall": "PASS", "range": {"all_within_1pct": true, "pass": true}}
  - range: infer p50/p95 -/- ms, total p50/p95 -/- ms
  - thermal status histogram {"0": 200}, battery °C {"max": 36.2, "min": 36.2}
- bdd_val_fp32_diagnostic: gates {"object": {"pass": true, "rate": 0.9929006085192698, "threshold": 0.95}, "overall": "PASS"}

## Charts

![lane_culane_f1.png](lane_culane_f1.png)
![object_bdd_map.png](object_bdd_map.png)
![depth_range_absrel.png](depth_range_absrel.png)
![phone_parity.png](phone_parity.png)

_offline research analysis; not a real-vehicle safety system_
