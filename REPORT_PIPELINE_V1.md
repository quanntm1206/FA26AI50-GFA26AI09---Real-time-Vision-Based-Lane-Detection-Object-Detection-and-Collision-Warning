# Báo cáo pipeline ADAS một camera — prototype v1 (Object + Lane + Depth/Khoảng cách/TTC)

Ngày: 2026-10-11 · Nhánh `khang/prototype-pipeline-v1` · Hướng dẫn chạy: `HANDOFF_KHANG_PROTOTYPE_V1.md`
· Báo cáo chi tiết module khoảng cách: `Phân chia/Khang/adas-geodepth/reports/geodepth_report.md`

Số liệu Object/Lane là của phần Quân/Triết, trích từ tài liệu handoff (nguồn ghi ở từng dòng). Số liệu Depth/Fusion/TTC do Khang đo,
file gốc nằm trong `Phân chia/Khang/adas-geodepth/results/`. Mọi số latency đo trên RTX 5060 Ti → PROVISIONAL (chính thức: RTX 4060).

## 1. Tóm tắt
| Module | Model (prototype v1) | Kết quả chính |
|---|---|---|
| Object | YOLOv10s @640 (BDD100K, 10 class) + ByteTrack + yolo11s-cls loại thân xe (car 4 lớp, truck 4 lớp) | BDD val mAP50-95 0.297; loại xe top-1 val 0.910 / 0.947 |
| Lane | CLRNet-R18 ONNX (dự phòng UFLD-R18) + chiếu lên mặt đường theo camera profile | CULane F1 0.806 |
| Depth / khoảng cách | **B-shape**: tam giác đồng dạng `Z = f·H/h` với H theo loại xe + residual MLP (1.5k tham số × 3 seed) trên hình dạng box chuẩn hoá theo intrinsics; fuse ground cue; Kalman theo track | KITTI test (chia theo ngày, n = 2,776): **AbsRel 0.0709** (hàm runtime 0.0769) vs DisNet 0.0920, tam giác đồng dạng thuần 0.1017, Depth Anything V2 0.294 |
| Tích hợp | runtime song song real-time của handoff + `--fusion-hook khang.fusion_hook:hook` | 10 FPS KITTI: e2e p50 41 ms / p95 69 ms; `FUSION_HOOK_ERROR` 0 trên 7 sequence; gate `--role khang` **OVERALL READY 6/6** |

## 2. Kiến trúc

```
camera / video
   │  (frame + timestamp; --source-fps 10: frame đến lúc đang bận bị bỏ — dữ liệu cũ không dùng để cảnh báo)
   ├──► Object worker : YOLOv10s → ByteTrack → yolo11s-cls (box ≥ 48 px, conf ≥ 0.7 car / 0.6 truck) ──► track_frames.jsonl
   ├──► Lane worker   : CLRNet-R18 ONNX (CUDA EP) → biên làn pixel → chiếu mặt đường (camera profile) ──► lane_frames / lane_ground.jsonl
   └──► Depth worker  : Depth Anything V2 Metric Outdoor Small, mỗi 3 frame (644×364) ──► depth map
                │
                ▼  fusion hook (geodepth.integration.handoff_hook.FusionEngine), mỗi frame, mỗi track
   cue size   : Z_A = f_y·H(loại xe)/h  → Z_B = Z_A·exp(MLP(log h/f_y, log w/f_x, log diag/f, w/h, chạm mép, P(loại xe)))
   cue ground : tia qua điểm chạm đáy box (cần calib)        cue depth : median DAv2 trong lõi box (báo cáo, không fuse)
   fuse_range_cues (inverse-variance, lệch > 3σ → abstain) → GeometricRangeFilter (Kalman CV) → TTC (hồi quy 10 mẫu)
   → classify_track_lane_relation (lane_ground, ≤ 300 ms) → classify_warning → track_range_risk.jsonl
                ▼
   render_run.py → overlay.mp4 (box màu theo mức cảnh báo, Z ± σ, TTC, lane ego)
```

Luật fail-closed (FUS-02): cue > 300 ms bị bỏ; không cue hợp lệ / cue mâu thuẫn → null + reason code; track xuất hiện lại hoặc
range Kalman ≤ 0 → reset; lane không hợp lệ → `UNKNOWN` → `in_ego_path = null` → mức `safe`; box chạm mép ảnh → prior theo class + σ × 2;
một detection lỗi không làm mất các track khác của frame; `presentation = OFF` (chưa dùng để cảnh báo thật).

## 3. Object (Quân/Triết)
Nguồn: `HANDOFF_KHANG/README.md` (bản gói 07, 2026-10-07), `models/result_*.json` trong gói, `reports/vehicle_type_silver_eval.json`.
| Hạng mục | Kết quả |
|---|---|
| Detector YOLOv10s @640, BDD100K 10 class | mAP50-95 0.297 (BDD val); gate máy 1 `OVERALL READY {'PASS': 5}` |
| Tracker ByteTrack (config đóng băng) | KITTI 0000: offline = song song 154/154 frame |
| Loại thân xe yolo11s-cls | top-1 val car 0.910 (low 0.944, minibus_van 0.861, pickup 0.741, tall 0.854) / truck 0.947; silver BDD (AI gán, người kiểm 50 mẫu đồng thuận 0.98): car kept 0.853 @ coverage 0.893, truck kept 0.85 @ coverage 0.645 |
| Đo lại trong pipeline của Khang | KITTI Object: ~55% box xe < 48 px → không có loại xe (`results/objects/type_probs48_summary.json`) |

Bản mới hơn trên nhánh handoff (v2/v2.2, gói 08–10; **chưa dùng trong prototype v1**): YOLOv8s @960 mAP50-95 0.320, BoT-SORT KITTI
held-out IDF1 0.717 / MOTA 0.639, mask yolov8s-seg 0.254, `two_wheelers`, ego corridor (nguồn: `HANDOFF_KHANG/README.md` hiện tại).

## 4. Lane (Quân)
Nguồn: `HANDOFF_KHANG/README.md`, `reports/lane_culane_check.json` (gói 07).
| Hạng mục | Kết quả |
|---|---|
| CLRNet-R18 ONNX | CULane F1 0.806; 1,000 ảnh CULane: số lane khớp decoder chính thức 100%, lệch trung bình 0.017 px |
| Lane → mặt đường | KITTI 0000: làn hợp lệ rộng ~3 m; frame thiếu 2 biên → fail-closed có reason |
| Giới hạn | chỉ kiểm trên CULane; trên KITTI 0000 có ego-lane giả ở đường không kẻ vạch |
| Latency trong pipeline (KITTI 0000, 10 FPS) | lane infer p50 16.8 ms / p95 20.3 ms |

## 5. Depth / Khoảng cách / TTC (Khang)
### 5.1 Phương pháp và quá trình nghiên cứu
- Metric chính **AbsRel** (= |Ẑ−Z|/Z): paper KITTI đều báo; không bị xe xa chi phối; tỉ lệ với sai số TTC.
- GT = khoảng cách dọc tới góc gần nhất của đáy box 3D. Split **theo ngày ghi hình** (nhóm calib): train g0, val g1, test g2+g3.
  Split chuẩn KITTI rò rỉ ngày ghi hình → chỉ dùng để đặt cạnh số paper.
- Chọn model **chỉ trên val**, test mở **1 lần** (`results/TEST_OPENED.json`). 4 vòng nghiên cứu (R1–R4) + ablation, ghi tại
  `adas-geodepth/reports/logs/research_log.md`.
| Vòng | Thử | Kết quả val (AbsRel) |
|---|---|---|
| R1 | tam giác đồng dạng theo class (G1) vs theo loại xe (A) | 0.0722 → 0.0679 (có ý nghĩa) |
| R2 | DisNet, DAv2, residual B (feature pixel) | DisNet 0.0606; B dao động theo seed 0.063–0.076; DAv2 0.252 |
| R3 | B feature camera (có vị trí dọc), fusion ground | 0.136–0.174: tia mặt đường không chuyển được sang ngày khác |
| R4 | **B-shape** (chỉ hình dạng box, chuẩn hoá intrinsics) + loại xe ≥ 24 px | **0.0488–0.0506**, thắng DisNet có ý nghĩa ở 3/3 seed |

### 5.2 Kết quả test (KITTI Object, n = 2,776, box GT) — `results/eval/eval_p_day_final_*`
| Method | AbsRel | MAE (m) | RMSE (m) | δ1 | Δ vs DisNet [CI95] |
|---|---|---|---|---|---|
| **B-shape, loại xe ≥ 48 px** | **0.0709** | **2.09** | 3.32 | 0.937 | −0.0211 [−0.0230, −0.0192] |
| B-shape, loại xe ≥ 24 px (model chốt nghiên cứu) | 0.0730 | 2.15 | 3.31 | 0.943 | −0.0189 [−0.0208, −0.0170] |
| Hàm size-cue chạy trong runtime (`results/runtime_parity/`) | 0.0769 | 2.19 | 3.43 | 0.924 | −0.0150 [−0.0168, −0.0132] |
| DisNet (3 seed) | 0.0920 | 2.56 | 3.64 | 0.918 | — |
| A: tam giác đồng dạng theo loại xe | 0.0939 | 2.98 | 5.07 | 0.897 | +0.0020 |
| G1: tam giác đồng dạng theo class | 0.1017 | 3.11 | 5.24 | 0.876 | +0.0097 |
| Depth Anything V2-S median trong box | 0.2942 | 7.92 | 9.76 | 0.342 | +0.2022 |

B-shape thắng ở mọi khoảng cách: 0–10 m 0.058 (DisNet 0.093), > 50 m 0.081 (DisNet 0.089).
Paper protocol (split 3DOP, Car, n = 12,545): B-shape 0.0585 vs DisNet tái lập 0.0627 (Zhu & Fang ICCV 2019 báo 0.150–0.188 nhưng GT
LiDAR khác → không so tuyệt đối). Vì sao tốt hơn (ablation): xem §6 của báo cáo module.

### 5.3 End-to-end trong runtime (box YOLO, 10 FPS) — `results/tracking/`
| | KITTI 0000–0003 (cùng ngày/camera với train) | KITTI 0018–0020 (ngày test) |
|---|---|---|
| AbsRel fused / sau Kalman | 0.087 / 0.093 | 0.141 / 0.147 |
| AbsRel size cue / ground cue | 0.121 / 0.156 | 0.108 / 0.761 |
| MAE Car / Pedestrian sau Kalman | 2.09 m / 0.20 m | 3.52 m / 1.55 m |
| TTC MAE (GT TTC ≤ 10 s) | 2.96 s | 3.34 s |
| Warning P / R (proxy \|lateral\| ≤ 1.5 m) | 0 / 0 (8 GT) | 0.18 / 0.19 (21 GT) |

### 5.4 CARLA (FUS-03, 300 frame Town10HD, không tune) — `results/carla/`
mask_median (mask oracle CARLA) AbsRel 0.166 · box_core_median 0.162 · box_full_median 0.178 · **fused 0.108** (MAE 4.52 m, n = 454).

## 6. Tích hợp, hiệu năng, kiểm định
| Hạng mục | Kết quả |
|---|---|
| Gate `gate_handoff.py --role khang` | ART-01, ENV-01, DEP-01 (327 depth frame), FUS-01 (size prior có nguồn), FUS-02 (6,664 row, 342 track), FUS-03 → **OVERALL READY** (`results/submission_meta/gate_report.json`) |
| Latency KITTI 0000 @10 FPS (runtime gói 07) | e2e p50 41 ms, p95 69 ms; object p50 37 ms, depth p50 30 ms (mỗi 3 frame), lane 17 ms; 153/154 frame |
| Runtime v2.2 trên nhánh này + profile v1 | `fusion_hook_errors` 0, FUS-02 0 lỗi; bỏ ~29–36 frame trong 4 s đầu (runtime cũ: 2) — đã báo Quân |
| Test | geodepth 82 passed; `gates/tests` + `khang/tests` 221 passed, 6 skipped |
| Video | `demo/geodepth_demo.mp4` trong zip (KITTI 0000–0003, 1,038 frame) |

## 7. Giới hạn
1. TTC và cảnh báo chưa đạt (TTC MAE ~3 s): nhiễu khoảng cách từ box YOLO, Kalman mặc định, GT cảnh báo chỉ là proxy, lane CLRNet
   chưa kiểm trên KITTI/VN. Mọi cảnh báo để `presentation = OFF`.
2. Ground cue sai khi pitch/độ dốc khác calib → làm fused kém hơn size cue ở ngày test.
3. Prior `bus`/`motorcycle` từ nuScenes (σ giả định 10%); `bicycle` = KITTI Cyclist (gồm người lái). Xe máy VN thường bị detector BDD
   gọi là `bicycle` (handoff v2.1) → khoảng cách xe máy chưa đáng tin.
4. Classifier loại xe train trên BDD: ~55% box xe < 48 px không có loại xe; ngưỡng 48 px là luật đóng băng của runtime.
5. Số liệu chỉ trên KITTI (Đức, ban ngày) + CARLA; chưa có dữ liệu camera/đường VN có GT khoảng cách.

## 8. Bước tiếp theo (v2)
| Việc | Lý do |
|---|---|
| Chạy và đánh giá với gói 10 (yolov8s @960 + BoT-SORT + mask) — `--profile v22_pkg10` | detector/tracker tốt hơn; có mask → cue `mask_median` thật |
| Dùng `two_wheelers` + ego corridor (`frame["corridor"]`) để chọn đối tượng tính TTC | đúng AGENTS.md v2.2; giảm cảnh báo sai |
| TTC theo tốc độ phình box (Dagan 2004) + tune Kalman trên seq train 0000–0012 | TTC hiện yếu |
| Tắt ground cue khi chưa có ước lượng chân trời/pitch online (handoff đã có `--horizon objects`) | ground cue phá fused ở ngày khác |
| Thu dữ liệu A73 có GT khoảng cách (vd thước/laser, LiDAR điện thoại) | kiểm trên camera thật của nhóm; chốt B-shape vs B-pixel |
| Đo latency chính thức trên RTX 4060 (INT-01) | yêu cầu nghiệm thu |
