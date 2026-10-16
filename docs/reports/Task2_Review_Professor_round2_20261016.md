# Phản biện vòng 2 (subagent vai giáo sư, skill ml-cpv-research) — báo cáo commit a384930, 40 trang

## Ghi chú kiểm chứng của Claude (sau khi nhận review)
- N2 (lead time −0,5 s của scale-TTC): ĐÚNG — `scale_ttc_safegap_test.json`.
- N4 (v6 có 30/32 episode): ĐÚNG — lượt chạy ep003 và ep019 có 0 dòng `track_range_risk` nên scorer bỏ qua; báo cáo phải nói.
- N16 (81 vs 94 event): GIẢI THÍCH ĐƯỢC — `lane_events_score.py:99` loại event detector nằm trong 11 cửa sổ "unsure" (đối xứng với việc loại nhãn unsure). Báo cáo chưa nói; nếu tính 13 event đó là FP thì G2 = 69/94 = 0,734 → cần ghi như phân tích độ nhạy.
- Các mục khác chưa kiểm lại độc lập; số liệu reviewer trích đều có file + key.

---

## 1. Verdict
**Đạt có điều kiện — 6,0/10** (vòng 1: 5,0).

| Tiêu chí | Vòng 1 | Vòng 2 |
|---|---|---|
| Phương pháp thực nghiệm | 4,5 | 5,5 |
| Baseline & so sánh | 5,0 | 5,5 |
| Claim & kết luận | 4,0 | 6,0 |
| Trình bày | 6,0 | 6,0 |

Sửa văn bản tốt; các thí nghiệm mới ở 4.9 mở ra lỗi phương pháp mới; hệ thống tên "Collision Warning" nhưng phần cảnh báo bắt được 0 sự kiện.

## 2. Trạng thái lỗi vòng 1
| ID | Trạng thái | Trang | Lý do |
|---|---|---|---|
| C1 | Sửa một phần | 2, 27–28 | Tóm tắt/Bảng 25 ghi lần đầu G3 = 0,94 FAIL; Bảng 24 và Hình 30 vẫn tô PASS bằng số post-hoc; chưa có tập test gán nhãn mù; mẫu số precision mập mờ (N16) |
| C2 | Sửa văn bản, lộ lỗi mới | 1–2, 13, 31 | FT1r4 Town07 = 0,817 ≈ FT1r3a 0,821 (lỗi vạch vàng đôi chưa sửa); Bảng 1 ghi "PASS (simulator)" cạnh Town07 FAIL; Hình 12 trộn nhãn C7/C13 |
| C3 | Sửa một phần | 2, 30–31, 33 | Có TTC CARLA (âm), ghi chưa bật cảnh báo; tên đề tài vẫn "Collision Warning"; chưa giải thích fusion kém (ground cue AbsRel 0,426, RMSE 212 m) |
| C4 | Gần như đã sửa | 1–2, 34 | Còn caption Hình 25 "chạy real-time 10 FPS" và "Real-time" trong tên đề tài |
| M1 | Đã sửa | 14–15 | File `decision_h3b_v1.json` vẫn ghi status "GO on second look" |
| M2 | Sửa một phần | 14 | Còn: 85% ảnh có gợi ý Claude, chỉ frame CLRNet thấy làn, mixed n = 1 |
| M3 | Sửa một phần, mâu thuẫn | 18–19, 34 | Hình 21(b) "Test mở 1 lần", bỏ b_pixel 0,0558, trộn A-prior ≥48 px với B-shape ≥24 px; caption Hình 22 "B-shape tốt nhất ở mọi dải" sai |
| M4 | Đã sửa | 21 | RT-01 @960 có parity |
| M5 | Sửa một phần, mâu thuẫn | 8, 17 | Bảng 5 và chữ tr. 8 vẫn "xe máy VN gọi đúng 69% → 81%" khi không có GT |
| M6 | Sửa một phần | 25–26 | Caption Hình 29/Bảng 23 vẫn "tương đương" (int8 so int8); con số 55% so khác tập ảnh (1k @320 vs 10k @960) |
| M7 | Gần như đã sửa | 29, 31 | Xem N14 |
| M8 | Sửa một phần | 31, 34 | Chưa có phương sai seed; thiên lệch chọn trên val (N12); chọn tracker 0,873 vs 0,861 chưa kiểm định |
| M9 | Sửa tên, chưa thí nghiệm | 6–7 | Chưa có κ người–người; câu diễn giải κ bị dữ liệu bác (N17) |
| M10 | Sửa một phần | 34 | FA/h chưa thành gate chính; 32/h từ 2 sự kiện trong 3,8 phút, không CI |
| M11 | Đã sửa | 12, 34 | |
| M12 | Đã sửa | 14, 33 | |
| M13 | Sửa một phần | 34 | Thiếu: crop BDD gửi LLM (license); NĐ 13/2023/NĐ-CP; chính sách lưu/xoá dữ liệu |
| m1, m2, m3, m7, m9 | Đã sửa | | |
| m4, m5, m8, m10 | Sửa một phần | | m5: Bảng 16 không ghi máy, ΔmAP −0,0022 lệch số parity khác; m10: thiếu mốc thời gian |
| m6 | Chưa sửa | 29–32 | Dấu thập phân "," và "." lẫn lộn |
| m11 | Chưa sửa | 18 | Classifier chỉ có số trên val nhưng ghi PASS |

## 3. Vấn đề mới
| ID | Mức | Trang | Vấn đề | Bằng chứng |
|---|---|---|---|---|
| N1 | Critical | 30–31 | Tập TTC thiếu lực (v6: 28 frame dương, 10 sự kiện, 0 sự kiện < 2 s); safegap runtime không phát cảnh báo nào nên "FA 0,0/phút" vô nghĩa; CI recall [0,0] suy biến | `ttc_fcw_v6.json`, `ttc_fcw_safegap.json` |
| N2 | Major | 31 | Scale-TTC "bắt 2/24" nhưng lead time trung vị −0,5 s (trễ); cửa sổ chấm tính cả cảnh báo trễ | `scale_ttc_safegap_test.json` |
| N3 | Major | 30 | MAE TTC so trên các tập frame khác nhau (coverage 0,44 / 0,52 / 0,42) | |
| N4 | Major | 30 | v6 có 30/32 episode, không giải thích (ep003, ep019) | |
| N5 | Major | 30–31 | Chưa xác minh định nghĩa `gt_gap_m`; dòng KITTI (GT giả |lateral| ≤ 1,5 m) đặt cạnh CARLA | |
| N6 | Major | 31 | "TTC chỉ đúng về trung vị" là overclaim (2,3 s so với ngưỡng 3 s); KITTI precision cảnh báo = 0 không rút hệ quả | |
| N7 | Critical | 3.3, Bảng 1 | Fusion kém hơn size cue, chưa giải thích, vẫn deploy | `kitti_ttc_eval_v22_pkg10.json` range.ground_m / core_m |
| N8 | Major | 31–32 | INT-01 so sánh không xen kẽ; S1 +18% nằm trong biên trôi nhiệt đã ghi nhận; không đưa log xung nhịp; chọn S1 post-hoc làm số chính | |
| N9 | Minor | 32 | "Ba thay đổi giữ nguyên hành vi" không đúng với S2 (ΔmAP +0,0006) | |
| N10 | Minor | 31–32 | Chi phí BoT-SORT 22,1 vs 24,0 ms cho cùng cấu hình; đổi metric filtered/unfiltered sau khi chấm | |
| N11 | Minor | 32 | Kích thước GMC trên KITTI (1242 px) khác A73 (1920 px) | |
| N12 | Major | 31, 34 | Bootstrap trên val đã dùng chọn best.pt; 2 so sánh không hiệu chỉnh; 500 resample; mAP tính lại 0,2990 vs 0,2999; "tốt hơn thật" overclaim | `bootstrap_v1.json` |
| N13 | Major | 2, 31 | FT1r4 Town07: bên trái 0,665, route t7road20 0,677, 3,5% cảnh báo sai khi giữ làn | `town07_metrics_FT1r4_v1.json` |
| N14 | Major | 2, 31 | int8 A73 GO với 3 cặp, trung vị 1,551 sát ngưỡng; cặp nguội ×1,38; chưa đo fps toàn app với int8 | `b5_a73_latency_v1.json` |
| N15 | Major | 27, 34 | FA ≈ 32/h từ 2 sự kiện / 0,063 h; CI Poisson ~4–114/h | |
| N16 | Major | 27 | 81 vs 94 event detector không giải thích; nếu tính là FP thì G2 = 0,734 (xem ghi chú kiểm chứng: loại do cửa sổ unsure) | `metrics_test_v2.json` |
| N17 | Minor | 7 | Câu diễn giải κ bị dữ liệu bác (5 cặp solid→broken ở tập có gợi ý) | `kappa_v1.json` |
| N18 | Major | 4.9 | Bảy thí nghiệm viết protocol và chạy trong ngày sau review; không công bố commit/thời điểm khoá protocol | |
| N19 | Major | 5.2 | Hạn chế thiếu: dữ liệu A73 một ngày/tuyến/xe; sim-to-real của TTC; val vừa chọn vừa báo cáo cho object; tập TTC thiếu sự kiện | |
| N20 | Minor | 22 | Trang 22 trống; Bảng 1 trạng thái lẫn lộn | |

## 4. Đối chiếu số liệu
28 nhóm số truy vết được về JSON. Lệch/thiếu nhất quán: chi phí tracker 22,15 vs 24,01 ms; protocol TTC 32 vs 30 episode; mAP tính lại 0,2990 vs 0,2999. Cần giải thích: 94 vs 81 event; h3b "GO" trong file vs "post-hoc" trong báo cáo; Hình 21(b) trộn hai cấu hình lọc.

## 5. Lỗi còn tồn
| ID | Mức | Mục | Vấn đề | Cách sửa | Loại | Công sức |
|---|---|---|---|---|---|---|
| R1 | Critical | Tên đề tài, 4.9 | "Collision Warning" nhưng recall cảnh báo 0, lead −0,5 s | Đổi phụ đề / hoặc FCW tối thiểu chấm trên ≥ 50 sự kiện | Văn bản / thí nghiệm | 15 ph / 1–2 ngày |
| R2 | Critical | 3.3 | Fusion kém hơn size cue | Báo AbsRel từng cue; tắt ground cue hoặc trọng số theo phương sai; chấm lại KITTI 0018–0020 | Thí nghiệm rẻ | 2–3 h |
| R3 | Major | 4.9 | TTC: FA=0 vì không cảnh báo, MAE khác tập frame, thiếu ep, lead time bị bỏ | Báo số cảnh báo, lead time, MAE trên phần giao; giải thích ep thiếu; thêm kịch bản phanh gấp | Văn bản + thí nghiệm | 1 h / 1 ngày |
| R4 | Major | 3.3 | b_pixel giấu; "Test mở 1 lần", "tốt nhất mọi dải" sai | Vẽ lại với mọi phương pháp đã chấm; sửa caption | Văn bản + vẽ | 45 ph |
| R5 | Major | 4.6 | 81 vs 94; FA/h không CI; silver post-hoc | Giải thích + G2 độ nhạy; CI Poisson; tập mù | Văn bản / thí nghiệm | 30 ph / Task 3 |
| R6 | Major | 4.9 | INT-01 không xen kẽ | ABBA baseline/S1 × 5 cặp + log xung nhịp + CI | Thí nghiệm | 2 h |
| R7 | Major | 3.2, 4.9 | Bootstrap trên val chọn checkpoint | Ghi thiên lệch; bỏ "thật"; đưa chi phí vào luật chọn | Văn bản | 20 ph |
| R8 | Major | 1–2, 13 | Town07 FAIL mà Bảng 1 ghi PASS; Hình 12 trộn version | Sửa trạng thái; vẽ lại Hình 12 | Văn bản | 30 ph |
| R9 | Major | 2, 31 | int8 A73 GO trên 3 cặp | ≥ 10 cặp ABBA ổn định nhiệt; fps toàn app | Thí nghiệm | 1–2 h |
| R10 | Major | 8 | "gọi đúng 69→81%" | "tỉ lệ dự đoán motorcycle" | Văn bản | 5 ph |
| R11 | Major | 25–26 | Bảng 23/Hình 29 int8 vs int8; 55% khác tập | Thêm cột PC @960 cùng tập 1k | Văn bản + eval | 30 ph |
| R12 | Major | 5.2–5.3 | Hạn chế/đạo đức thiếu | Bổ sung | Văn bản | 30 ph |
| R13 | Major | 4.9 | Không kiểm được khoá protocol trước | Bảng commit + thời điểm protocol vs kết quả | Văn bản | 30 ph |
| R14 | Major | 1.2 | κ người–người; câu κ sai | Sửa câu; gán mù ≥ 100 mẫu | Văn bản / thí nghiệm | 10 ph / 3 h |
| R15 | Minor | 4.9 | S2 "giữ hành vi"; 2 số chi phí GMC; metric filtered; scale GMC | Ghi chú | Văn bản | 20 ph |
| R16 | Minor | Toàn bài | Dấu thập phân; trang trống; chữ hình nhỏ; mốc Task 3; caption "real-time" | Trình bày | Văn bản | 1 h |
| R17 | Minor | 3.2 | Classifier chỉ val nhưng PASS | Ghi rõ / chấm tập giữ riêng | Văn bản / eval | 10 ph / 1 h |

## 6. Câu hỏi hội đồng
1. "Collision Warning" bắt đúng bao nhiêu trên 34 sự kiện TTC < 3 s; vì sao FA 0/phút không phải ưu điểm?
2. Cảnh báo scale-TTC có lead time −0,5 s thì có giá trị gì?
3. Ground cue RMSE 212 m, vì sao vẫn trong fusion?
4. b_pixel 0,0558 tốt hơn B-shape 0,0709, sao vẫn "Test mở 1 lần", "tốt nhất mọi dải"?
5. 94 vs 81 event; G2 còn đạt không?
6. FT1r4 vẫn trượt Town07; các vòng sửa có giải quyết vạch vàng đôi?
7. YOLOv8s "tốt hơn thật" 0,26 điểm trên val đã chọn best.pt, 1 seed — hợp lệ? Sao không chọn v10s nhẹ hơn?
8. INT-01 20,5 → 24,2 fps trong khi trôi nhiệt ~25–30% — chứng minh không phải nhiễu?
9. int8 A73 GO với 3 cặp, cặp nguội ×1,38; fps toàn app với int8?
10. Có commit chứng minh protocol khoá trước? Dữ liệu VN từ một chuyến đi — tổng quát dựa vào đâu?

## 7. Điểm mạnh
Tóm tắt trung thực; tự chấm TTC dù âm; ABBA CPU có CI; bootstrap theo cụm H3 v2; giữ kỷ luật held-out cho GMC; RT-01 @960 có parity; 28/28 nhóm số truy vết được.

**Điều kiện đạt:** sửa R1–R5, R7, R8, R10, R11 (chủ yếu văn bản ~4–5 h; R2 thí nghiệm rẻ ~2–3 h).
