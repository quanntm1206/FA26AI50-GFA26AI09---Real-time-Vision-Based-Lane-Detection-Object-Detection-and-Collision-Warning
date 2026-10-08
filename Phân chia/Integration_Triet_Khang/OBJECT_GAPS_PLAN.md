# OBJECT_GAPS_PLAN.md — gap còn lại của phần Object và kế hoạch xử lý (2026-10-08)

Điểm xuất phát (đã đo, `protocol/tracking_protocol_v2.json`): yolov8s @960 + BoT-SORT + FP16, mask từ yolov8s-seg fine-tune @960,
vehicle_type theo track. Paper được trích ở đây có trong `REFERENCES.md` mục 3b (đã kiểm tên/nguồn).

Luật chung cho mọi phase:
- So sánh/chọn chỉ trên **tập chọn** (BDD val; KITTI 0000–0010). KITTI 0011–0020 và mọi tập "báo cáo" chỉ chạy **một lần** cho cấu hình đã chốt.
- Mỗi thay đổi = file protocol/result mới, không sửa đè protocol cũ; latency FINAL chỉ trên RTX 4060 laptop.
- Cursor code + chạy theo `CURSOR_TASK.md`; Claude thiết kế, kiểm số thật, commit.

## 1. Gap (có bằng chứng)
| ID | Gap | Bằng chứng | Mức ảnh hưởng tới cảnh báo va chạm |
|---|---|---|---|
| O-G1 | **Người đi bộ và xe 2 bánh yếu** | BDD val @960 AP50-95: pedestrian 0.341, rider 0.246, motorcycle 0.216, bicycle 0.254 (car 0.509). KITTI held-out pedestrian IDF1 0.629 / MOTA 0.514 (car 0.810 / 0.776) | **cao**: đối tượng dễ tổn thương; giao thông VN chủ yếu xe máy |
| O-G2 | Object nhỏ/xa và xe đỗ sát nhau | KITTI, cấu hình cũ (yolov8s-seg @640): xe cao 25–50 px sót 69 %, hàng xe đỗ bị gộp 1 box; ở cấu hình v2 (yolov8s @960) hàng xe đỗ đã tách được nhưng chưa đo lại recall theo kích thước (→ P1) | trung bình (xa = ít khẩn cấp, nhưng cần sớm cho TTC) |
| O-G3 | Mask phủ thấp cho car | KITTI 0000: car 29 % box có mask (pedestrian 87 %); seg chỉ train 7K ảnh BDD | trung bình (cue mask-median của Khang; box-core vẫn có) |
| O-G4 | Đánh giá tracking tự viết, không có HOTA | `track_tools.py` evaluator v2 (CLEAR-MOT + IDF1); HOTA = null | trung bình (bằng chứng cho báo cáo, so sánh với paper) |
| O-G5 | Chưa đo độ bền đêm/mưa | vehicle_type đêm 0.683 (silver); detector chưa có số theo timeofday/weather | **cao** (đêm/mưa là lúc dễ tai nạn) |
| O-G6 | Confidence chưa hiệu chỉnh | chưa đo ECE; Khang dùng confidence trong fusion/warning | trung bình |
| O-G7 | Chưa có latency FINAL + chưa tối ưu engine | mọi số là RTX 5060 Ti PROVISIONAL; object worker là nút thắt (33 ms khi chạy chung GPU) | **cao** cho real-time |
| O-G8 | Không có dữ liệu Việt Nam để kiểm | BDD (Mỹ), KITTI (Đức), nuImages (Boston/Singapore) | **cao** cho kết luận "dùng được ở VN" |
| O-G9 | Class `train` AP ≈ 0, truck vehicle_type coverage 0.32 | 15 instance val; silver truck | thấp (ghi giới hạn) |

## 2. Hướng giải theo paper / bằng chứng
| Gap | Hướng | Cơ sở |
|---|---|---|
| O-G1 | (a) fine-tune có **repeat factor sampling** cho rider/motorcycle/bicycle/pedestrian; (b) **trộn nuImages** (pack đã build: 67,279 ảnh train, 16,710 motorcycle + 16,950 bicycle + 163,348 pedestrian instance) — map class sang BDD; (c) tracker chuyên người: **OC-SORT**, **Deep OC-SORT**, BoT-SORT `with_reid` | LVIS (Gupta 2019) RFS; OC-SORT (Cao CVPR 2023); Deep OC-SORT (Maggiolino 2023); BoT-SORT (Aharon 2022) |
| O-G2 | **SAHI** slicing (inference + fine-tune) cho object nhỏ — chỉ dùng offline/ROI xa vì latency; imgsz 960 đã áp dụng | SAHI (Akyon 2022): +6.8 AP inference, +12.7 AP fine-tune (FCOS) |
| O-G3 | seg train thêm nuImages (mask chính thức); hoặc **MobileSAM** lấy mask theo box detector | nuScenes/nuImages (Caesar 2020); MobileSAM (Zhang 2023, ~10 ms/ảnh) |
| O-G4 | chạy **TrackEval** chính thức (KITTI 2D box) → HOTA/DetA/AssA + so với evaluator v2 | HOTA (Luiten 2020) |
| O-G5 | đo BDD val theo `attributes.timeofday` / `weather` (nhãn chính thức BDD); kiểm ngoài miền trên **ACDC** (đêm/mưa/sương/tuyết) | BDD100K (Yu 2020); ACDC (Sakaridis 2021) |
| O-G6 | đo ECE theo class; **temperature scaling** hoặc calibration theo vị trí/kích thước box | Guo 2017; Küppers 2020 |
| O-G7 | export **TensorRT FP16** (Ultralytics `export format=engine half=True`) cho detector/seg; đo lại trên RTX 4060 | tài liệu Ultralytics export (không phải paper) |
| O-G8 | tự thu + gán nhãn tập nhỏ VN (300–500 frame, CVAT có sẵn trong repo) **chỉ để đánh giá** | — (quy trình dữ liệu) |

## 3. Kế hoạch theo phase
### P1 — Đo nền đầy đủ (không đổi model) · ~0.5–1 ngày
- Việc: (1) BDD val @960 theo timeofday/weather × class; (2) recall theo khoảng cách quy đổi (chiều cao box) cho pedestrian/2 bánh; (3) ECE theo class;
  (4) TrackEval chính thức trên KITTI (cấu hình v2 đã chốt, tập báo cáo — chỉ là đánh giá lại cùng output, không chọn gì); (5) latency trên RTX 4060.
- Ra: `reports/object_baseline_v2.json` + bảng trong báo cáo. Gate: không đổi.
- Xong khi: có đủ 5 bảng; số TrackEval vs evaluator v2 lệch < 0.01 IDF1 (nếu lệch → sửa evaluator hoặc ghi rõ).

### P2 — Tracker cho người đi bộ / xe 2 bánh · ~1 ngày
- So trên KITTI 0000–0010: BoT-SORT (hiện tại), BoT-SORT `with_reid`, OC-SORT, Deep OC-SORT (dùng bản cài đặt chính thức/boxmot nếu license phù hợp; ghi version).
- Chọn theo HOTA + IDF1 pedestrian, ràng buộc latency tracker ≤ +3 ms/frame. Chạy tập báo cáo 1 lần → `tracking_protocol_v3.json` nếu thắng.
- Xong khi: pedestrian IDF1 tập chọn tăng ≥ 0.03 mà car không giảm > 0.01; nếu không đạt → giữ v2, ghi kết quả âm.

### P3 — Detector cho người + 2 bánh (dữ liệu + sampling) · ~1.5–2 ngày GPU
- Thí nghiệm (đều fine-tune từ yolov8s v1 @960, cùng lịch ft960): A = RFS trên BDD; B = BDD + nuImages (map class, bỏ rider/train của nuImages);
  C = A + B. SAHI chỉ đo inference offline cho object < 32 px.
- Chọn trên BDD val (per-class AP pedestrian/rider/motorcycle/bicycle + mAP tổng không giảm > 0.005) và KITTI 0000–0010 (tracking v2).
- Xong khi: AP trung bình 4 class yếu tăng ≥ 0.02; đăng ký pack/result mới trong `dataset_registry`/protocol mới.

### P4 — Mask phủ cao hơn · ~1 ngày
- A = seg fine-tune thêm nuImages (mask chính thức); B = MobileSAM prompt bằng box detector. Đo trên BDD ins_seg val (mask AP) + KITTI 0000 (tỉ lệ box có mask theo class, latency).
- Chọn: tỉ lệ car có mask ≥ 60 % mà worker mask p50 ≤ 15 ms (RTX 4060) — nếu B đạt mà A không, thêm backend `mask=mobilesam`.

### P5 — Độ bền + hiệu chỉnh confidence · ~1 ngày
- Kết quả P1 theo timeofday/weather → nếu đêm tụt > 0.05 AP: fine-tune có tăng tỉ lệ ảnh đêm (sampling) — chọn trên BDD val đêm.
- ACDC: chỉ đánh giá (detect/seg) → số ngoài miền cho báo cáo.
- Calibration: temperature scaling theo class (Guo 2017); nếu ECE còn phụ thuộc kích thước box → thử multivariate (Küppers 2020). Xuất `calibration_v1.json` cho Khang.

### P6 — Triển khai real-time · ~1 ngày
- TensorRT FP16 cho detector + seg (+ classifier nếu đáng); kiểm parity mAP (lệch ≤ 0.002) và output track giống ONNX/PyTorch trên KITTI 0000.
- Đo pipeline song song trên RTX 4060: mục tiêu cấu hình D (README gói): ≥ 29.5 FPS, e2e p95 ≤ 66 ms. Gói 09 cho Khang.

### P7 — Kiểm trên dữ liệu Việt Nam · song song, phụ thuộc người gán nhãn
- Thu 3–5 video dash-cam VN (ngày/đêm/mưa), gán nhãn 300–500 frame (box 10 class BDD + track id cho xe máy/người) bằng CVAT.
- Chỉ đánh giá (không train) → bảng "BDD/KITTI vs VN" để kết luận mức dùng được; nếu tụt mạnh → đề xuất thu thêm để fine-tune (phase sau).

Thứ tự: **P1 → (P2 ∥ P3) → P4 → P5 → P6**, P7 chạy song song khi có người gán nhãn. Ưu tiên cao nhất: O-G1, O-G5, O-G7, O-G8.
