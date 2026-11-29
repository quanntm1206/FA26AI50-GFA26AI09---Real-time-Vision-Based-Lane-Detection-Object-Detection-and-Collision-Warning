# Khung nghiên cứu của đồ án: câu hỏi, bằng chứng, phạm vi

Ngày 2026-11-26. Tài liệu này sắp xếp các kết quả đã có (protocol `docs/reports/app/app_fps_protocol_v1.json`, amendment 1–72 và
`stats_plan_v1`) thành ba câu hỏi nghiên cứu cho luận văn. Mỗi số dưới đây có trong protocol kèm file nguồn, sha256 và commit; không có số
mới nào được tạo ra trong tài liệu này.

## 1. Bài toán và đóng góp

**Bài toán.** Cảnh báo va chạm phía trước (FCW) bằng một camera điện thoại tầm trung (Galaxy A73, Snapdragon 778G), chạy thời gian thực
trên máy, trong giao thông hỗn hợp Việt Nam (nhiều xe hai bánh).

**Đóng góp.**
1. Một pipeline FCW camera đơn chạy hoàn toàn trên điện thoại (phát hiện, làn, khoảng cách, TTC, cảnh báo) với kiểm tra parity PC ↔ phone.
2. Phân tích định lượng nguồn mất thời gian cảnh báo bằng thang oracle trong CARLA (amendment 72) và đối chiếu với tiêu chuẩn NHTSA NCAP
   (amendment 71).
3. Đo sai lệch hệ thống của khoảng cách camera đơn với xe hai bánh (+30 đến +73 %), giải thích vì sao các tín hiệu dựa trên khoảng cách
   kém trên xe máy.
4. Một bộ đánh giá tín hiệu giảm cảnh báo sai có đăng ký trước (amendment 59–70), gồm một kết quả dương (S12, bản đồ đường có dải phân
   cách) và các kết quả âm có lý do.

## 2. Câu hỏi nghiên cứu và bằng chứng

### RQ1 — Khả thi: pipeline camera đơn trên điện thoại tầm trung có chạy được thời gian thực với độ chính xác đủ cho FCW không?

| Bằng chứng | Kết quả | Nguồn |
|---|---|---|
| Tốc độ trên A73 chạy pin, máy mát | 12.64 / 12.20 Hz trung bình mỗi lần chạy 20 phút (đích ≥ 10) | `final_kpi_v1.md` (G1 A1 / A2) |
| Tốc độ khi máy nóng (thermal MODERATE) | 9.80 / 5.17 Hz, mất cảnh báo thật ở 560 s | `final_kpi_v1.md`, `thermal_fps_v18.md` |
| FCW trên KITTI chạy trên phone | recall 0.709 (đích ≥ 0.70), cảnh báo sai 1.637 /phút (đích ≤ 1.0, chưa đạt) | `final_kpi_v1.md` |
| Pipeline mặc định S12 trên A73 | ~12.1 Hz chạy pin (ABBA amendment 59) | `s12_improve_v68.md` |

**Trả lời:** khả thi khi máy mát (đạt ≥ 10 Hz); giới hạn nhiệt là rào cản thực tế khi chạy lâu.

### RQ2 — Giới hạn: FCW ngưỡng TTC trên camera đơn mất thời gian cảnh báo ở khâu nào, và còn cách chuẩn bao xa?

| Bằng chứng | Kết quả | Nguồn |
|---|---|---|
| Kịch bản chuẩn NHTSA NCAP trong CARLA (72.4 km/h, 7 lượt mỗi kịch bản) | Còi bật khi TTC thật còn 1.07 s (xe trước đứng yên, cần ≥ 2.1), 1.01 s (chạy chậm, cần ≥ 2.0), 0.88 s (phanh 0.3 g, cần ≥ 2.4): **0/7 ở cả ba** | amendment 71 |
| Thang oracle (31 ca va chạm cảnh báo được) | Nguồn mất lớn nhất là ngưỡng còi TTC 1.5 s so với mức 2.4 s (trung vị 1.4 s); thứ hai là nhận dạng / chọn xe trước / khoảng cách (0.6 s); ước lượng TTC ~0.3 s ở xe hơi. H72 được ủng hộ (khoảng tin cậy bootstrap không chứa 0) | amendment 72 |
| Sai lệch khoảng cách camera đơn | Xe hai bánh bị ước lượng xa hơn thực tế +73 % (< 10 m), +39 % (10–20 m), +30 % (20–40 m); xe hơi +35 % / +12 % / −2 % | amendment 72 |
| Cổng khoảng cách `on40` | Ở 72.4 km/h, giới hạn ≤ 40 m làm cảnh báo sớm nhất chỉ còn ≈ 2.0 s | amendment 71 |
| Tín hiệu báo sớm hơn (ETTC, CAMP, nới ngưỡng) | Tăng cảnh báo sai trên A73 1.6–8 lần | amendment 66a, 67, 68 |

**Trả lời:** giới hạn chính nằm ở thiết kế quy tắc (ngưỡng còi 1.5 s và cổng 40 m), không phải ở mạng nhận dạng. Nhưng không thể chỉ
nâng ngưỡng, vì trên dữ liệu thật mọi cách báo sớm hơn đều làm cảnh báo sai tăng mạnh. Với xe hai bánh, sai lệch khoảng cách là nút thắt
thứ hai.

### RQ3 — Giảm cảnh báo sai: tín hiệu ngữ cảnh nào giảm cảnh báo sai mà không làm mất mối nguy thật?

| Tín hiệu | Kết quả | Nguồn |
|---|---|---|
| **S12** — bản đồ OSM offline, chặn xe ngược chiều trên đường có dải phân cách | Cảnh báo sai mức ≥ 1 giảm **−2.0 /h (95 %: −3.8 đến −0.4)**, 0 mối nguy mất; còi sai −1.3 /h (95 %: −2.9 đến 0.0, chưa kết luận) | amendment 59, `stats_plan_v1` |
| Hình học / động học của box (R13–R16), hành lang hiệu chuẩn (H1) | Bớt được cảnh báo sai nhưng mất ≥ 5 mối nguy → FAIL | amendment 68 |
| Bản đồ v2 (số làn, đèn tín hiệu) | OSM Việt Nam chỉ 6 % đường có số làn → không tác dụng; gần đèn đỏ là mối nguy thật | amendment 69a |
| Tài xế đã phanh | Mất mối nguy → FAIL | amendment 69b |
| Đèn phanh (classifier train trên CARLA) | F1 0.61 CARLA, 0.21 A73 → không chuyển được sang ảnh thật | amendment 69d |
| Cảnh báo bám đuôi (headway 0.8 s, chỉ hiển thị) | A73 3.0 /h, không bật sai ở ca an toàn; xe hơi 12/12 nhưng xe máy 14/24 → FAIL | amendment 70 |

**Trả lời:** chỉ tín hiệu độc lập với ảnh (bản đồ) cho cải thiện có khoảng tin cậy rõ ràng; các tín hiệu dựa trên box / khoảng cách bị
giới hạn bởi chính sai số nhận dạng mà chúng muốn bù.

## 3. Thước đo cảnh báo

- Cảnh báo sai / giờ, kèm khoảng tin cậy Poisson chính xác 95 %.
- **PPV của cảnh báo** = cảnh báo đúng / (đúng + sai), theo Parasuraman và cộng sự (1997): S0 0.527 (95 %: 0.451–0.602) mức ≥ 1 và
  0.586 (0.469–0.694) còi; S12 0.547 (0.470–0.623) và 0.621 (0.501–0.729). Khoảng một nửa số cảnh báo là đúng.
- Thời gian cảnh báo trước va chạm và TTC thật lúc cảnh báo, đối chiếu mức NHTSA.

## 4. Phương pháp chung

- Mỗi thay đổi được đăng ký trong protocol (gate, luật quyết định) trước khi có số; một thay đổi mỗi lần; gate không nới sau khi có số; kết
  quả âm được ghi lại.
- Ba lớp dữ liệu: CARLA 0.9.16 (có ground truth va chạm, khoảng cách, TTC), KITTI (LiDAR), A73 thật ở Việt Nam (nhãn của người lái).
- Chọn tham số bằng leave-one-segment-out trên 11 đoạn A73; luật chấm: cảnh báo sai bớt − 10 × mối nguy mất > 0.

## 5. Phạm vi áp dụng và giới hạn

- **Một điện thoại, một tài xế, một khu vực (TP.HCM), ban ngày**; tập đánh giá A73 gồm 11 đoạn (2.98 h, 87 mối nguy thật) và 4 đoạn dev
  (1.33 h). Kết luận về A73 không khái quát cho đêm, mưa, điện thoại khác hoặc vùng khác.
- **Nhãn do một người gán** (người lái); chưa đo độ đồng thuận giữa hai người gán (Cohen's κ) vì không có người gán thứ hai.
- **Mô phỏng:** các kết luận về thời gian cảnh báo dựa trên CARLA; đèn phanh xe hai bánh không được render trong CARLA 0.9.16.
- **Kích thước mẫu:** ca va chạm cảnh báo được trong CARLA 31 (oracle), 21 (NHTSA); ca imminent thật trên A73 chỉ 1, nên không kết luận
  được về còi ở ca khẩn cấp thật.
- **Không phải kiểm định an toàn:** đây là nghiên cứu hệ thống cảnh báo, không đánh giá phản ứng của tài xế.

## 6. Tài liệu liên quan (đã kiểm nguồn)

| Nguồn | Dùng để |
|---|---|
| Dagan, Mano, Stein, Shashua. *Forward collision warning with a single camera*. IEEE IV 2004, doi 10.1109/IVS.2004.1336352 | Baseline TTC từ tỉ lệ box (họ phương pháp `ekf_h`) |
| NHTSA NCAP, Final Decision Notice ADAS Roadmap, 11/2024 | Mức TTC tối thiểu LVS 2.1 s, LVM 2.0 s, LVD 2.4 s (amendment 71) |
| ISO 15623:2013, Forward vehicle collision warning systems | Chuẩn FCW hiện hành (bản 2002 đã bị thay); nội dung chưa đọc (trả phí) |
| Parasuraman, Hancock, Olofinboba. *Alarm effectiveness in driver-centred collision-warning systems*. Ergonomics, 1997 | PPV / tần suất nền của cảnh báo (chỉ đọc metadata) |
| You et al. *CarSafe app*. MobiSys 2013, doi 10.1145/2462456.2465428 | Tiền lệ cảnh báo an toàn lái xe trên smartphone |
| Kiefer et al. 2003 (CAMP FCW) | Thuật toán cảnh báo 3 mức thử ở amendment 67 |

## 7. Việc không làm được và lý do

- Tập đánh giá A73 mới: không có thêm chuyến chạy xe (quyết định của owner).
- Độ đồng thuận nhãn: cần người gán thứ hai.
