# FA26AI71 — Báo cáo phần Object (tới 2026-11-04)

> **Superseded** by the full English report [`FA26AI71_Object_Report.md`](FA26AI71_Object_Report.md) (2026-11-04), which covers the whole project and fixes caveats found in review. Kept for history.

Phạm vi: detector + tracking cho cảnh báo va chạm trên camera hành trình (dashcam/điện thoại A73), gồm fine-tune trên dữ liệu Việt
Nam (D4/W2/R5), model nano cho điện thoại (E5), đo trên điện thoại thật (Samsung Galaxy A73) và ảnh hưởng tới FCW/TTC.
Mọi số dưới đây lấy từ file kết quả (đường dẫn ở cuối mỗi mục). Không dùng BDD100K test, CULane test hay tập niêm phong.

## Tóm tắt

| Câu hỏi | Kết luận | Mức bằng chứng |
|---|---|---|
| Fine-tune thêm dữ liệu A73 (W2) có tốt hơn D1 trên đường VN không? | **R1** (công thức D4-7c ở imgsz 1280) được nhận: AP7 +0.057 (fold A) và +0.059 (fold B), CI95 > 0 cả 2 fold | moderate, **provisional** (chờ duyệt mù của người) |
| Bỏ class pedestrian + bicycle (R5) có giúp không? | **NO-WIN**: AP5 không tăng, motorcycle/rider giảm | moderate |
| Model nano cho điện thoại giữ được gate G1 không? | **Có**: yolo11n TFLite fp16 0.5745–0.5788 ≥ 0.5673 ở cả 2 seed | strong (2 seed + D-d) |
| Nano + dữ liệu A73 (D-d) so với nano chỉ BDD (D-b) trên A73? | +0.074 AP7 [+0.059, +0.100]; **ngang yolov8s D1** | weak (1 seed) |
| Detector E5 chạy được trên A73, khớp PC không? | Có: parity A/C/D qua (mAP lệch ≤ 0.005, box khớp 99.45 %) | strong |
| Cấu hình nhanh nhất qua G1 trên A73 | **544x960 fp16, LiteRT GPU tuned**: 9.6 FPS khi chạy 10 phút chỉ object (bản đang deploy 5.1) | moderate |
| FPS cả pipeline trên điện thoại | 3.6–4.8 FPS, **nút thắt là lane** (CLRNet ~485 ms/3 frame), không phải object | strong (đo tách) |

## 1. Baseline
- **D1** = YOLOv8s fine-tune 960 trên BDD100K (RFS), seed 17: BDD val mAP50 (7 class: pedestrian, rider, car, truck, bus,
  motorcycle, bicycle) **0.6303**, mAP50-95 0.3797 (tái lập trong E5, `d1_sanity.json`, sha `f5d7772f`).
- Tham khảo: D1 trên đủ 10 class BDD val mAP50 0.585; một model card YOLOv8s trên Hugging Face báo 57.93 mAP50 trên split test (nguồn không peer-review, split khác — chỉ để định cỡ).
- Bộ đánh giá trên A73: 597 frame người duyệt (GT4 + 409 verdict W2 = **GT4w2**), chia 2 fold theo session (A 298, B 299 frame),
  model train trên fold này chấm trên fold kia; AP7 pooled, bootstrap cặp theo session (2000 lần, seed 17).

## 2. W2 / R5 — fine-tune với dữ liệu Việt Nam
Pre-registration: `docs/reports/review2/w2_w3_preregistration.md` (+ addendum 2026-10-30, 10-31, 11-02), quyết định
`D:\FA26AI71_d4\w2_decision.json`.

| Fold test | D1 AP7 | R1 AP7 | R1 − D1 (CI95) |
|---|---|---|---|
| A | 0.4360 | 0.4928 | **+0.0568** [+0.0227, +0.1036] |
| B | 0.4213 | 0.4799 | **+0.0586** [+0.0410, +0.0935] |

- Guard: BDD7 mAP50-95 của 6 run R1 0.392–0.395 (≥ 0.3747); KITTI TTC MAE tốt hơn D1 ~0.10 s, first-seen không đổi; latency
  total p95 7.56 ms ≤ 8.48 ms (TensorRT 1280). R3 (cùng công thức ở 960) trượt fold A.
- Độ nhạy (không đổi quyết định): ở min-conf 0.15 mức tăng còn +0.013 / +0.016 và CI chứa 0 → phần lớn mức tăng nằm ở box độ tin
  cậy 0.15–0.25; bỏ từng session không đổi dấu.
- **Provisional**: 409 verdict box mới do agent duyệt; cần người duyệt mù 2 trang (`d5/blind_v1`, `d5/blind_w2`) rồi `agreement.py`.
- **R5** (bỏ pedestrian + bicycle, 5 class): AP5 − AP5(D4-7c) fold A +0.005 [−0.004, +0.023], fold B −0.004 [−0.009, +0.009];
  motorcycle −1.12 điểm (A), rider −1.88 điểm (B) → **NO-WIN**. Chi phí an toàn: R5 chỉ còn box 15–27 % pedestrian thật dưới class khác.
- Gói runtime R1: `D:\FA26AI71_d4\pipeline_material\object_r1\` (`yolov8s_best.pt`, `r1_1280.onnx`, `result_r1_seed17.json`).

## 3. Ảnh hưởng tới FCW / TTC (R1 so với detector runtime pkg10)
Cùng code (`wt_cursor_fcw2 59a2ae4`, `wt_khang_proto 46034a1`), cùng cờ (`--fcw-scale --fcw-lead-source lane+corridor`); chỉ báo cáo.

**A73, 6 clip ~59 phút** (`D:\FA26AI71_d4\w4\fcw_r1_gate_v1.json`):

| Arm | Onset cảnh báo / 10 phút | Sau cổng chiều cao lead 34.2 px |
|---|---|---|
| pkg10 (yolov8s 960) | 22.1 | 14.3 |
| R1 (1280) | **19.3** | **13.8** |

Onset chưa được gán nhãn đúng/sai cho các run mới (số trên là tổng onset). 2 run rơi nhiều frame (pkg10 clip 122655: 251, R1 clip
105903: 241) — ghi chú khi đọc.

**CARLA** (`D:\FA26AI71_d4\carla_r1\carla_r1_summary_v1.json`, scorer `score_ttc.py`):

| Capture | TTC median lỗi (s) base / R1 | Sự kiện TTC < 3 s bắt được base / R1 | Cảnh báo sai (frame/phút) base / R1 |
|---|---|---|---|
| v6 (32 ep) | 2.25 / 2.19 | 0/10 / 0/10 | 1.26 / **0.63** |
| safegap (32 ep) | 1.29 / 1.40 | 0/24 / 0/24 | 0 / 0 |
| fcw_v2 (51 ep) | 0.80 / 0.76 | 45/55 / **50/55** | 0 / 0 |

R1 không làm xấu chỉ số nào; recall sự kiện fcw_v2 0.82 → 0.91. Lead time median −1.9 s ở cả hai (cảnh báo sau khi TTC < 3 s bắt đầu)
— là đặc tính của runtime, không phải detector.

## 4. E5 — model nano cho điện thoại
Chi tiết: [`docs/reports/e5/E5_report.md`](../e5/E5_report.md), zip `E5_m1quan-5060ti_20261101.zip` (sha `a2c7eb94…2312`).

| Run | Model | Data | mAP50 TFLite fp16 544x960 | G1 ≥ 0.5673 |
|---|---|---|---|---|
| D-a | yolo26n s17 | BDD RFS | 0.5742 | ✅ |
| D-b | yolo11n s17 | BDD RFS | 0.5748 | ✅ |
| D-c | yolo11n s29 | BDD RFS | 0.5745 | ✅ |
| D-d | yolo11n s17 | BDD RFS + A73 fold A ×10 | **0.5788** | ✅ |

- yolo11n thắng yolo26n theo mAP50 .pt (0.5800 vs 0.5742); 2.59 M params, 8.3 GFLOPs @960x544.
- 10 class (`D:\FA26AI71_d4\phone_e5\nano10_val.json`): D-a 0.402, D-b 0.406, D-c 0.403, D-d 0.408.
- **D-d trên A73 fold B** (299 frame giữ lại, `D:\FA26AI71_d4\phone_e5\e5dd_foldB_v1.json`): AP7 D-d 0.422, D-b 0.348, D1 0.419–0.423;
  D-d − D-b **+0.074** [+0.059, +0.100]; D-d − D1 +0.000 [−0.015, +0.032]. Thêm 298 frame A73 đưa nano lên ngang yolov8s (lớn ~4 lần)
  trên đường VN. 1 seed → weak.
- Lane CLRNet-R18 640x256 (cùng đợt E5): CULane VAL F1 0.7942 (G4 ≥ 0.779).

## 5. Trên điện thoại Samsung Galaxy A73
Protocol (khoá trước khi đo): `docs/reports/e5/phone_bench_protocol_v1.json`, `phone_fps_protocol_v1.json`; deviation:
`phone_fps_deviations.json`. App `AdasProto` nhánh `app/exp-e5-phone-bench`; LiteRT 1.4.2 (Interpreter, GpuDelegate) cho TFLite.

### 5.1 Parity điện thoại ↔ PC (300 ảnh BDD val, cùng file model, replica PC của đúng code app)
| Cấu hình | mAP50 phone / PC | Box khớp IoU ≥ 0.5 | Gate A/C/D |
|---|---|---|---|
| 544x960 fp16 GPU tuned | 0.5863 / 0.5829 | 0.9945 | ✅ |
| 544x960 fp16 CPU | 0.5878 / 0.5829 | 0.9945 | ✅ |
| 544x960 int8 CPU | 0.5833 / 0.5802 | 0.9825 | ✅ |
| 544x960 int8 GPU tuned | **0.5227** / 0.5802 | 0.7665 | ❌ |

### 5.2 Tốc độ và độ chính xác theo cấu hình (bench ảnh tĩnh, total = pre + infer + post)
![Pareto](../e5/phone_fps_v1_pareto.png)

| Cấu hình | ms p50 | FPS bench | BDD val mAP50 (7) | Qua G1 |
|---|---|---|---|---|
| 320x576 int8 GPU | 27.4 | 36.5 | 0.453 | ❌ |
| 384x672 fp16 GPU | 40.3 | 24.8 | 0.505 | ❌ |
| 448x800 fp16 GPU | 55.5 | 18.0 | 0.544 | ❌ |
| 544x960 int8 GPU | 62.9 | 15.9 | 0.575 | ✅ (nhưng trượt parity) |
| **544x960 fp16 GPU tuned** | **74.6** | **13.4** | **0.575** | ✅ |
| yolov8s int8 320 (đang deploy) | 72.0 | 13.9 | — | — |
| 544x960 fp16 CPU | 425.3 | 2.4 | 0.575 | ✅ |

GpuDelegate "tuned" (cho phép tính fp16, ưu tiên tốc độ bền, cache) + buffer input dùng lại: 83.9 → 74.6 ms ở 544x960.

### 5.3 Chạy liên tục 10 phút (clip A73 tự quay, cả pipeline của app, không sạc pin)
| Detector | Lane | FPS | det_ms p50 | Nhiệt cao nhất |
|---|---|---|---|---|
| E5 320x576 GPU | tắt | 25.2 | 27 | MODERATE |
| **E5 544x960 fp16 GPU (chọn)** | tắt | **9.6** | 66 | MODERATE |
| yolov8s int8 320 (deploy) | tắt | 5.1 | 78 | **SEVERE** |
| E5 544x960 fp16 GPU | bật | 3.65 | 67 | LIGHT |

- **Cấu hình chọn** (luật pre-register: FPS cao nhất trong các cấu hình qua G1 và parity): **E5 yolo11n D-b 544x960 fp16, GPU tuned**.
  App mặc định chưa đổi — là đề xuất.
- Khi bật lane, CLRNet 800x320 fp32 chạy nối tiếp ~485 ms mỗi 3 frame → mọi detector kẹt ở 3.6–4.8 FPS. Đã chuyển cho phần lane
  (tách thread, int8/GPU cho CLRNet). Chính sách nhiệt của app (`ThermalPolicy.kt`: trần 8 FPS, 3 FPS ở MODERATE) cũng cần xem lại.
- Đề xuất ngoài protocol: dùng **D-d** (cùng kiến trúc, cùng tốc độ, tốt hơn trên A73) làm model điện thoại sau khi chạy parity.

Ảnh/video demo trên điện thoại (không đưa lên git): `D:\FA26AI71_d4\phone_e5\media\` + `README.md`.

## 6. Kết quả âm tính đã ghi
- R5 bỏ class: NO-WIN (mục 2).
- Cổng chiều cao box cho FCW (small-box N1, exploratory): giảm onset sai nhưng sau cổng vẫn còn 4.0–14.0 onset/10 phút trên các clip; trên CARLA chưa chứng minh an toàn ở tốc độ > 60 km/h → chỉ là đề xuất cho phần pipeline, chưa vào runtime (`docs/reports/review2/small_box_preregistration.md`).
- GT5 (agent tự gán nhãn) pilot 2: recall 0.69 < 0.85 → dừng, quay về nhãn người (D5 dùng CVAT pre-label + người sửa).
- Int8 trên GPU delegate: nhanh hơn 16 % nhưng sai lệch mAP −0.057 so với PC → loại.
- Độ phân giải < 544x960: nhanh tới 36 FPS nhưng mAP giảm 3–12 điểm → loại.

## 7. Việc còn lại
- Người duyệt mù 2 trang verdict (`d5/blind_v1`, `d5/blind_w2`) → κ → bỏ nhãn provisional của W2.
- Gán nhãn đúng/sai cho onset FCW mới của R1 (sau cổng: 82 onset).
- D5: gán nhãn CVAT (pre-label GT4w2) rồi train 2 fold × 3 seed (pre-registration `d5_preregistration.md`).
- Parity điện thoại cho D-d; thêm seed cho D-d nếu muốn kết luận mạnh hơn.
- Phần lane: tăng FPS (prompt đã giao session lane).

## Nguồn số liệu
| Mục | File |
|---|---|
| W2/R5 | `D:\FA26AI71_d4\w2_decision.json`, `d5\r5_cost_v1.json`, `docs/reports/review2/w2_w3_preregistration.md` |
| FCW A73 / CARLA | `D:\FA26AI71_d4\w4\fcw_r1_gate_v1.json`, `D:\FA26AI71_d4\carla_r1\*.json`, scripts `D:\FA26AI71_d4\w4\fcw_r1.sh`, `carla_r1.sh` |
| E5 | `D:\FA26AI71_d4\out\E5_m1quan-5060ti_20261101\*/result.json`, `docs/reports/e5/E5_report.md` |
| D-d fold B, nano 10 class | `D:\FA26AI71_d4\phone_e5\e5dd_foldB_v1.json`, `nano10_val.json` |
| Điện thoại | `docs/reports/e5/phone_bench_v1.json`, `phone_fps_v1.json` (+ chart), raw `D:\FA26AI71_d4\phone_e5\runs\` |
