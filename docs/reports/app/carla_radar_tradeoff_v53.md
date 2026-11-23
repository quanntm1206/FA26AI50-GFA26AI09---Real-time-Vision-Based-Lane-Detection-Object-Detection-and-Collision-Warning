# CARLA amendment 53: radar giúp giảm báo sai bao nhiêu, và đánh đổi báo sai / bỏ sót

Ngày: 2026-11-24. Protocol: `app_fps_protocol_v1.json` → `amendment_53`, đăng ký trước khi có số. Capture `E:/carla_onc/capture_onc_v2`, work `E:/week_runs/a53v2b`.

## TL;DR
- **Gate "kết quả tốt" KHÔNG ĐẠT.** Camera+radar chỉ giảm báo sai **43 %** (7.25 → 4.14/h, cổng corridor), không đạt mức ≥ 50 %. Tỉ lệ bỏ sót là **81 %** cho cả camera lẫn camera+radar, trong khi gate yêu cầu ≤ 1 %.
- **Bỏ sót là thật, không do scorer.** Ở CCFhos, xe ngược chiều được chọn làm lead **2.05 s sau** khi GT báo nguy hiểm (trung vị). Cảnh báo bật ngay lúc chọn lead, khi GT TTC còn 0.88 s, tức đã quá hạn TTC 1.5 s khoảng 0.6 s. Radar cho **cùng thời điểm** (thay range bằng radar không đổi được khâu chọn lead).
- **Oracle** (dùng trạng thái GT đầy đủ) cho 0 báo sai và 0 bỏ sót, lead time 2.71 s. Vậy bài toán giải được nếu biết **quỹ đạo**. Còn khoảng cách và vận tốc hướng tâm của radar thì không đủ.
- Theo pre-registration (`if_not`), làm **bước 10**: dừng hướng cải tiến bộ lọc, chuyển sang viết luận văn. Kết luận viết chính xác như sau: giới hạn nằm ở **dự đoán đường đi (path prediction)** của xe đối diện / cắt ngang, không ở độ chính xác đo khoảng cách của camera.

## Kết quả (gate subset = ONC_PASS + ONC_NARROW + CCFhos + CCFtap + VN_MIX, 78 tập, 0.966 h)
| Cấu hình | Điểm | Báo sai | Báo sai/h | Sự kiện | Bỏ sót | Bỏ sót % |
|---|---|---|---|---|---|---|
| camera | base | 7 | 7.25 | 198 | 161 | 81.3 |
| camera | S9 m3 | 5 | 5.18 | 198 | 162 | 81.8 |
| camera_radar | corridor hw1 / hw1.5 | 4 | 4.14 | 198 | 161 | 81.3 |
| camera_radar | oncoming m1–m6 | 5 | 5.18 | 198 | 161 | 81.3 |
| oracle | – | 0 | 0.00 | 198 | 0 | 0.0 |

Bỏ sót đếm cả 38 sự kiện "không kịp cảnh báo" (lúc bắt đầu đã có TTC ≤ 1.5 s). Nếu bỏ 38 sự kiện này ra, camera vẫn bỏ sót ít nhất 123/160 (≥ 77 %). Gate vẫn trượt.

Theo kịch bản (camera base → camera+radar corridor):
| Kịch bản | Onset | Báo sai | Sự kiện (không kịp) | Bỏ sót |
|---|---|---|---|---|
| CCFhos | 26 → 28 | 0 → 0 | 24 (0) | 24 → 24 |
| CCFtap | 10 → 7 | 0 → 0 | 13 (10) | 13 → 13 |
| ONC_PASS | 0 → 0 | 0 | 16 (14) | 16 → 16 |
| ONC_NARROW | 0 | 0 | 0 | 0 |
| VN_MIX | 77 → 78 | 7 → 4 | 182 (24) | 145 → 145 |

Hình: `carla_tradeoff_v53.png` (GT theo protocol) và `carla_tradeoff_v53_front.png` (post-hoc, GT chỉ tính actor nằm trong ±45° phía trước: camera 8.29/h, radar corridor 5.18/h, bỏ sót 72.9 %; kết luận không đổi).

## Chẩn đoán bỏ sót (CCFhos, 24 tập, trung vị)
| Đại lượng | camera | camera+radar |
|---|---|---|
| Lead được chọn sau khi GT báo nguy hiểm | 2.05 s | 2.05 s |
| Onset sau khi chọn lead | 0.0 s | 0.0 s |
| TTC app tại onset / TTC GT tại onset | 1.21 / 0.88 s | 1.22 / 0.88 s |
| Onset trễ so với hạn TTC 1.5 s | +0.6 s | +0.6 s |

Khâu chọn lead chỉ nhận xe đã nằm trong hành lang làn đường. Xe lấn làn hay cắt ngang chỉ vào hành lang khi đã quá gần. Radar đo range và vận tốc dọc tia, nên không báo sớm được việc xe sẽ đi vào làn. Muốn sớm phải có vận tốc ngang hoặc dự đoán quỹ đạo, là thứ oracle có.

## Sai lệch so với đăng ký (ghi nhận, không sửa sau khi thấy số)
- Town07 không có → ONC_NARROW chạy trên Town02. Khe hở khi đi trên Town02 không đủ hẹp để tạo nguy hiểm, nên ONC_NARROW có 0 sự kiện.
- Radar `points_per_second` 1500 → 20000 (capture v2). Lý do: mật độ điểm giả lập quá thấp (chỉ 19 % box có cụm điểm radar).
- VN_MIX chỉ được khoảng 30 phút thay vì 60, vì các drive trên Town10HD kết thúc sớm do va vào cây.
- `--front-only` là phân tích post-hoc, chỉ dùng để kiểm độ nhạy. Số chính thức theo GT đã đăng ký.
- ONC_PASS / ONC_NARROW: pipeline PC (GeoCorridor) không tái tạo được lỗi polygon làn của A73, nên camera ra 0 onset. Kịch bản xe đối diện trong CARLA **không** đo được loại báo sai chiếm ưu thế trên A73.

## Giới hạn
- GT hình học (ngoại suy vận tốc hằng trong 3 s) rộng tay trong giao thông dày (182 sự kiện / khoảng 0.5 h ở VN_MIX). Nó không mô hình việc tài xế phanh, nên tỉ lệ bỏ sót tuyệt đối bị thổi phồng. So sánh tương đối giữa các cấu hình vẫn hợp lệ, vì mọi cấu hình dùng cùng GT.
- Radar CARLA dạng raycast, không có nhiễu đa đường, nên là giới hạn trên cho radar. Ảnh CARLA khác ảnh A73.
- Không có ngưỡng nào từ CARLA được đưa sang app.

## Kết luận cho luận văn
Thêm khoảng cách và vận tốc hướng tâm chính xác (radar) chỉ giảm báo sai 43 % và không cứu được lần bỏ sót nào, trong khi oracle có quỹ đạo thì đạt 0/0. Nút thắt của FCW trước xe đối diện / cắt ngang là **dự đoán ai sẽ đi vào đường của mình**, không phải đo khoảng cách. Đây là giới hạn của cách đặt bài toán theo "lead trong hành lang làn", đúng với mọi cảm biến đo range, không riêng camera. Theo amendment 53, hướng cải tiến bộ lọc dừng ở đây.
