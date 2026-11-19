# Báo cáo cuối FA26AI71: hệ hỗ trợ lái xe bằng camera

File này do `scripts/report/build_final_report.py` sinh ra. Danh sách file nguồn và key đã đọc nằm trong `sources.json`.

## 1. Tổng quan hệ thống

Hệ thống dùng một camera, không dùng lidar. Báo cáo này gom số liệu từ các file JSON. Chỗ nào chưa có số thì ghi rõ lý do.

| Khối | Model PC (teacher) | Model điện thoại | Ghi chú |
|---|---|---|---|
| Object | D1 (YOLOv8s ft960 theo README.md), 7 lớp | yolo11n D-b 544x960 fp16 TFLite | BDD100K 7 lớp: pedestrian, rider, car, truck, bus, motorcycle, bicycle |
| Lane | CLRNet-R18 (800x320) | UFLDv2 student 800x320, QDQ trên HTP | CLRNet là teacher. Student chạy trong app F13. |
| Depth/range + TTC/FCW | FUc (range teacher), EKF-h (TTC) | range=app (mặc định), V2-M (tùy chọn) | TTC theo tỉ lệ box. Đo trên KITTI replay và clip A73. |
| App Android A73 | - | AdasTest trên Galaxy A73 (SM-A736B) | Biến thể mặc định = F13 |

Luồng xử lý: detector tìm vật thể, lane model tìm làn, range ước lượng khoảng cách, TTC tính thời gian va chạm, FCW cảnh báo.

## 2. Object

### 2.1 Teacher D1

D1 đạt sanity check: mAP50 0.6303, mAP50-95 0.3797 trên BDD val, 7 lớp, imgsz 960. Kết quả: PASS.
sha256 của D1: `f5d7772fcc0bdfa5478bab06559321322dd8b6ed3ffb192b44b8586499178f89`.
Hai cách chấm (ultralytics val và script layer A) cho số khác nhau. Không trộn hai cách trong một phép so.

### 2.2 Model điện thoại E5 D-b

| Chỉ số | D1 trên PC | D-b trên điện thoại |
|---|---|---|
| Tham số | 11139470 | 2591790 |
| GFLOPs (PC 960x960, điện thoại 544x960) | 64.49 | 8.30 |
| Kích thước file (MB) | 22.54 | 5.40 |
| mAP50 BDD val, ultralytics val | 0.6303 | 0.5748 |
| mAP50-95 BDD val, ultralytics val | 0.3797 | 0.3414 |
| mAP50 BDD val, script layer A (95% CI) | 0.6073 [0.5943, 0.6220] | 0.5629 [0.5498, 0.5777] |
| Độ trễ p50 (ms) | 7.03 | 63.75 |
| Độ trễ p95 (ms) | 12.56 | 71.73 |

PC đo forward của mạng trên RTX 5060 Ti, không gồm tiền xử lý và hậu xử lý. Điện thoại đo `det_ms` trong app (F13). Không so thẳng hai độ trễ này.
Chênh mAP50 điện thoại trừ PC (script layer A): -0.0444, 95% CI [-0.0641, -0.0247].
Tỉ lệ PC / điện thoại: tham số 4.30, GFLOPs 7.77, kích thước 4.17.

### 2.3 Gate G1 và thử nghiệm O2

Gate G1: mAP50 TFLite fp16 trên BDD val, 7 lớp, phải đạt 0.5673 hoặc hơn.

| Thử nghiệm | mAP50 | G1 |
|---|---|---|
| D-b 544x960 (TFLite fp16) | 0.5748 | PASS |
| O2 448x800 distill (last.pt, val 448x800) | 0.5513 | FAIL |

O2 là kết quả âm. last.pt đạt 0.5513, best.pt đạt 0.5511, cả hai thấp hơn 0.5673. Không dùng O2.

![Độ trễ các model điện thoại (E5)](../e5/phone_bench_v1_latency.png)

## 3. Lane

### 3.1 Teacher CLRNet-R18

| Chỉ số | Giá trị |
|---|---|
| CULane VAL F1 (3 seed, trung bình ± std) | 79.89 ± 0.43 |
| CULane test F1 (3 seed, trung bình ± std) | 79.14 ± 0.23 |
| CULane test F1 trong paper | 79.58 |
| Độ trễ PC p50 (ms, forward, RTX 5060 Ti) | 5.30 |
| Tham số | 11789966 |
| Kích thước file (MB) | 47.39 |

Số CULane test chạy ở Task 2 (nguồn: `lane_seed_results.json`; paper theo `Bao_cao_Lane_Task2_FA26AI71.md`). Báo cáo này không chạy lại test.

### 3.2 Student UFLDv2 800x320 (chạy trong F13)

| Chỉ số | Giá trị | Nguồn |
|---|---|---|
| VAL F1, QDQ u16 per-channel, chưa lọc | 0.7685 | app_fps_integration_issues.md (trích) |
| VAL F1 sau LaneCleaner v3 | 0.774805 | app_fps_integration_issues.md (trích) |
| Gate VAL F1 | >= 0.755368 | w640_seed17_summary.json (cùng gate) |
| G1 parity trên app, sau Cv2BilinearResize (HTP) | 0.953 | app_fps_integration_issues.md (trích) |
| G1 parity strict, 300 ảnh CULane val | 0.9033 (FAIL) | group_d_v1.json |
| G1 parity strict của CLRNet RFS | 0.9933 (PASS) | group_d_v1.json |
| Tham số (gồm scale và zero point QDQ) | 27409064 | phone_vs_pc_models.json |
| Kích thước file (MB) | 27.92 | phone_vs_pc_models.json |
| Độ trễ lane trên điện thoại p50 (ms) | 23.11 | phone_vs_pc_models.json |

Mức đồng ý với CLRNet trên PC (G3_frame, clip A73, trung bình 3 run):

| Biến thể | Agree rate |
|---|---|
| F0L | 0.8293 |
| F12L | 0.8556 |
| F12S | 0.8574 |
| F13 | 0.8435 |

F0L là CLRNet chạy trên điện thoại. Agree rate đo mức giống teacher, không đo độ đúng: clip A73 không có nhãn.

### 3.3 Student 640x256, 3 seed (bằng chứng yếu)

| Seed | Epoch tốt nhất | VAL full F1 | Gate | VAL F1 sau QDQ | test_used |
|---|---|---|---|---|---|
| 17 | ep10 | 0.7597 | PASS | 0.7644 | False |
| 29 | ep20 | 0.7585 | PASS | 0.7653 | False |
| 43 | ep25 | 0.7489 | FAIL | 0.7554 | False |

Gate: VAL full F1 >= 0.755368.
Bằng chứng yếu. 2/3 seed đạt gate. Trung bình 0.7557 ± 0.0059, hơn gate 0.0003. Độ lệch giữa các seed lớn hơn khoảng hơn đó.
CULane test chưa được dùng cho student này.

## 4. Depth/range + TTC/FCW

### 4.1 KITTI replay (16 sequence)

| Cấu hình | AbsRel | TTC MAE (s) | FCW F1 | FCW recall | Cảnh báo sai / phút |
|---|---|---|---|---|---|
| range=app, TTC=app (gốc) | 0.0997 | 37.23 | 0.0958 | 0.1455 | 3.27 |
| range=app, TTC=EKF-h | 0.0998 | 0.60 | 0.4983 | 0.6636 | 2.92 |
| range=app, TTC=ls5 | 0.0997 | 1.14 | 0.4962 | 0.6000 | 5.14 |
| range=FUc, TTC=app | 0.0792 | 28.89 | 0.0798 | 0.1182 | 3.16 |
| range=V2-M, TTC=app | 0.0896 | 47.44 | 0.0923 | 0.1364 | 3.27 |
| range=V2-M, TTC=EKF-h (BEST) | 0.0896 | 0.60 | 0.5102 | 0.6818 | 3.04 |

Quyết định theo luật đã đăng ký: range chọn `range=v2m,ttc=app,lead=app`, TTC chọn `range=app,ttc=ekf_h,lead=app`.
V2-M thay range=app: PASS. EKF-h thay TTC gốc: PASS.
FUc có AbsRel thấp nhất (0.0792) nhưng thay range=app: FAIL, vì FCW recall không đạt (FAIL).
EKF-h đưa TTC MAE từ 37.23 s xuống 0.60 s.
Trên KITTI v2 (dev/eval), CI95 của chênh lệch chứa 0 ở các so sánh lead và FUc, nên kết luận là chưa phân biệt (trích `app_test_v1.md`). Mặc định không đổi.

### 4.2 app_test_v1 trên điện thoại A73

19 run hợp lệ trên 21 run. FPS trung bình phút 5-20, nhóm A:

| Cấu hình lane | FPS phút 5-20 |
|---|---|
| lane tắt | 5.16 |
| CLRNet RFS (CPU) | 3.51 |
| student UFLDv2 (GPU) | 4.33 |
| CLRNet RFS với detector D-d | 3.19 |

Khoảng cách đo trên A73 chỉ mang tính định tính: camera điện thoại chưa hiệu chuẩn (trích `app_test_v1.md`).

![Depth và TTC trên KITTI replay](../app/kitti_depth_ttc.png)

## 5. FPS của app trên A73

Số lấy từ `app_fps_v1.json` của nhánh app_test (mới hơn nhánh này). Mỗi biến thể có 3 run hợp lệ, chạy bằng pin, 1200 s. Riêng F11U chỉ có 1 run.

| Biến thể | FPS phút 0-5 | warn_rate phút 5-20 | T10 (>= 10) | T15 (>= 15) |
|---|---|---|---|---|
| F0 | 5.24 | 3.19 | FAIL | FAIL |
| F2 | 5.84 | 4.06 | FAIL | FAIL |
| F3 | 6.66 | 5.69 | FAIL | FAIL |
| F4 | 8.11 | 7.47 | FAIL | FAIL |
| F7 | 9.60 | 8.63 | FAIL | FAIL |
| F8 | 10.16 | 9.55 | FAIL | FAIL |
| F9 | 9.75 | 7.88 | FAIL | FAIL |
| F0L | 5.19 | 2.67 | FAIL | FAIL |
| F11 | 10.93 | 10.27 | PASS | FAIL |
| F12 | 14.05 | 12.18 | PASS | FAIL |
| F12L | 14.06 | 11.60 | PASS | FAIL |
| F12S | 13.54 | 9.88 | FAIL | FAIL |
| F13 | 14.44 | 12.17 | PASS | FAIL |
| F11U | 17.50 | 14.75 | chỉ báo cáo (1 run) | chỉ báo cáo (1 run) |

### 5.1 Amendment 2 và 3

Ngưỡng agree của luật đổi mặc định = agree(F0L) − 0.05 = 0.8293 − 0.05 = 0.7793.

| Biến thể | Agree rate (G3_frame) | warn_rate phút 5-20 | Luật đổi mặc định |
|---|---|---|---|
| F12L | 0.8556 | 11.60 | PASS |
| F12S | 0.8574 | 9.88 | FAIL |
| F13 | 0.8435 | 12.17 | PASS |

Amendment 2: agree(F13) − agree(F12L) = -0.0121. Không kém hơn F12L: PASS.
G3 theo sự kiện của F13: FAIL. Với F12L và F13 gate này được thay bằng G3_frame.

### 5.2 Kết luận

- T10 (warn_rate >= 10): đạt ở F11, F12, F13, F12L.
- T15 (FPS >= 15): không biến thể nào đạt. Tốt nhất: F13 với 14.44.
- Mặc định đổi theo luật amendment 3: **F13** (warn_rate 12.17). Mặc định app = F13.
- Giới hạn nhiệt: F11U không giới hạn đạt 17.50 FPS và warn_rate 14.75. So với F13: +3.06 FPS, +2.58 warn_rate. F11U chỉ có 1 run.
- F12S thấp hơn T10 vì nhiệt: tỉ lệ mẫu MODERATE 62.9%, 63.8%, 0.0% cho ba run, warn_rate 8.81, 8.90, 11.92. Chỉ 3 run, nên đây là tương quan chưa kiểm định.

![FPS theo nhóm A (app_test_v1)](../app/app_test_fps.png)
![FPS và warn_rate theo biến thể (app_fps_v1)](../app/app_fps_v1.png)
![Amendment 2: FPS và G3_frame](../app/app_fps_v1_a2.png)
Hình `docs/reports/app/app_fps_v1_a3.png`: chưa có trong nhánh này.

## 6. Điện thoại so với teacher và so với model PC

### 6.1 Điện thoại so với teacher

Fidelity là mức đồng ý với teacher, không phải độ đúng. Clip A73 không có nhãn.

Lớp A, object, BDD val 10000 ảnh, mAP50 (95% CI):

| Phép đo | mAP50 |
|---|---|
| teacher so với GT (accuracy) | 0.6073 [0.5943, 0.6220] |
| phone replica so với GT (accuracy) | 0.5629 [0.5498, 0.5777] |
| phone replica so với teacher (fidelity) | 0.8592 [0.8468, 0.8728] |

Lớp B, clip A73, trung bình 3 run mỗi biến thể:

| Biến thể | Object mAP50 vs teacher | Lane agree vs CLRNet | Range AbsRel vs FUc (range=app) |
|---|---|---|---|
| F0L | 0.4816 | 0.8293 | 0.1017 |
| F12L | 0.4586 | 0.8556 | 0.1012 |
| F12S | 0.4577 | 0.8574 | 0.0998 |
| F13 | 0.4201 | 0.8435 | 0.0999 |

Cột range của V2-M trên A73 trống: không box nào có `v2m_m` hợp lệ trong cột điện thoại, nên chưa có số.

Gate theo giao thức đã đăng ký:

| Phần | Luật | Kết quả 1 | Kết quả 2 | Kết quả 3 |
|---|---|---|---|---|
| object | fidelity mAP50 >= mặc định − 0.02 | F12L: FAIL | F12S: FAIL | F13: FAIL |
| lane | G3_frame >= F0L − 0.05 | F12L: PASS | F12S: PASS | F13: PASS |
| range | AbsRel <= mặc định × 1.10 | V2-M: không đánh giá được | - | - |

Ngưỡng object trên A73: 0.4616. Ngưỡng lane: 0.7793.
Kiểm tra hiệu lực (Spearman giữa fidelity và accuracy theo segment) chưa tính được, nên các gate trên chỉ mang tính mô tả:

| Phần | Trạng thái |
|---|---|
| object | not computable |
| lane | not computable |
| range | not computable |

Khoảng cách lớn nhất trong phân rã lỗi (đơn vị theo metric của từng phần):

| Phần | Thành phần lớn nhất | Giá trị |
|---|---|---|
| object | a73_domain | 0.3775 |
| lane | quantization_runtime | 0.1707 |
| range | a73_domain | 0.0517 |

### 6.2 Điện thoại so với model PC

| So sánh | Quy mô | Tốc độ | Độ chính xác |
|---|---|---|---|
| Object: D1 PC → D-b điện thoại | 4.30 lần ít tham số hơn | 7.77 lần ít GFLOPs hơn | mAP50 -0.0444 [-0.0641, -0.0247] |
| Lane: CLRNet PC → student điện thoại | 11789966 → 27409064 tham số | độ trễ PC p50 5.30 ms, điện thoại p50 23.11 ms | agree rate trên CULane VAL: chưa có số (thiếu `lane_layer_a.json`) |
| Range: FUc → range=app | không có tham số học | - | AbsRel +0.0206 [0.0034, 0.0377] |
| Range: FUc → V2-M | không có tham số học | - | AbsRel +0.0104 [-0.0058, 0.0266] |

CI của chênh lệch gộp hai CI nguồn theo cách thận trọng, nên rộng hơn CI ghép cặp.

![Fidelity và accuracy theo từng phần](../app/phone_vs_teacher_v1.png)
![Điện thoại so với model PC](../app/phone_vs_pc_models.png)

## 7. Bảng gate

PASS và FAIL theo luật đã đăng ký trước khi chạy. Các luật không được nới.

| Phần | Gate | Kết quả | Số liệu | Nguồn |
|---|---|---|---|---|
| Object | D1 sanity (mAP50 BDD val, 7 lớp) | PASS | mAP50 0.6303 | d1_sanity.json |
| Object | E5 D-b G1: mAP50 TFLite fp16 >= 0.5673 | PASS | 0.5748 | D-b/result.json |
| Object | O2 448x800 distill G1 >= 0.5673 | FAIL | 0.5513 | O2_s17.json |
| Object | Parity detector điện thoại và replica (A, C, D) | PASS | A_map_abs_diff GPU 0.0032 | group_d_v1.json |
| Object | Fidelity trên A73: F13 >= F0L − 0.02 | FAIL | F13 0.4201, ngưỡng 0.4616 | phone_vs_teacher_v1_report.json |
| Lane | Student 800x320 VAL F1 >= 0.755368 | PASS | 0.7685 | app_fps_integration_issues.md |
| Lane | Student 800x320 G1 parity strict | FAIL | 0.9033 | group_d_v1.json |
| Lane | Student 640x256 VAL F1 >= 0.755368 (3 seed) | 2/3 PASS | 0.7557 ± 0.0059 | w640_seed*_summary.json |
| Lane | G3_frame: F13 >= F0L − 0.05 (amendment 3) | PASS | F13 0.8435, ngưỡng 0.7793 | phone_vs_teacher_v1_report.json |
| Lane | G3 theo sự kiện của F13 (chỉ báo cáo) | FAIL | thay bằng G3_frame | app_fps_v1.json |
| Range | V2-M thay range=app trên KITTI replay | PASS | AbsRel 0.0896 so với 0.0997 | kitti_replay_v1.json |
| Range | FUc thay range=app trên KITTI replay | FAIL | AbsRel 0.0792, FCW recall FAIL | kitti_replay_v1.json |
| TTC | EKF-h thay TTC gốc | PASS | MAE 37.23 s → 0.60 s | kitti_replay_v1.json |
| Range | V2-M so với app trên A73 (AbsRel vs FUc) | không đánh giá được | cột v2m_m trống trong run điện thoại | phone_vs_teacher_v1_report.json |
| App | T10: warn_rate phút 5-20 >= 10 (F13) | PASS | 12.17 | app_fps_v1.json |
| App | T15: FPS phút 0-5 >= 15 (F13) | FAIL | 14.44 | app_fps_v1.json |
| App | Luật đổi mặc định, amendment 3 (F13) | PASS | agree 0.8435, warn_rate 12.17 | app_fps_v1.json |

## 8. Việc còn mở

### Cần điện thoại

- Chạy range=V2-M trên A73: cột `v2m_m` trống ở mọi run hiện có, nên chưa có số AbsRel của V2-M trên clip A73.
- T15 chưa đạt: tốt nhất là F13 với 14.44 FPS (cần >= 15). F14 (thermal app_v10) chưa chạy.
- Chạy lại LiteRT 2.x có tính I/O (mục 14 trong `app_fps_integration_issues.md`).

### Cần nhãn

- Clip A73 không có nhãn. Mọi số trên A73 là fidelity với teacher, không phải accuracy.
- `lane_layer_a.json` chưa có: chưa đo agree rate của student so với teacher trên CULane VAL, nên chưa tách được lỗi capacity của lane.
- Spearman giữa fidelity và accuracy chưa tính được vì nguồn chỉ có số cấp tập, không có số theo segment.
- Cohen's kappa người và agent chưa có (trích `stale_numbers.md`).

### Test chỉ mở một lần, chưa chạy

- CULane test cho student: chưa chạy (`test_used` = False, False, False cho ba seed 640x256).
- BDD100K test: chưa mở, giữ nguyên cho lần đánh giá cuối.
