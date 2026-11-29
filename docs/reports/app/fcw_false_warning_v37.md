# FCW cảnh báo sai: benchmark, phân tích lỗi và các biện pháp (amendment 36–50)

Mọi số dưới đây đều lấy từ `docs/reports/app/app_fps_protocol_v1.json`, ở amendment tương ứng. Amendment được đăng ký trước khi có số; trường hợp phân tích sau khi đã có số thì ghi rõ "post-hoc".

## 1. Đo thế nào
| Tầng | Dữ liệu | Định nghĩa "sai" | Đơn vị |
|---|---|---|---|
| KPI đồ án | KITTI tracking, 16 chuỗi (test), 3 chuỗi (dev) | Không khớp sự kiện TTC < 2.7 s trong ground truth | lần/phút, R |
| So sánh công nghiệp (chính) | A73 lái thật (drive_20261004, 4.31 h; dev 4 đoạn, test 11 đoạn ≈ 3 h) | Owner chấm tay theo IVBSS (xe nằm trên đường đi thực tế hoặc dự định) | lần/giờ, CI Poisson |
| So sánh phụ | comma2k19 Chunk_1 (3.12 h, cao tốc) | Radar `live20` TTC ≤ 4 s; proxy phanh của comma | lần/giờ |

Lấy IVBSS làm cách đo chính vì nghiên cứu thực địa của NHTSA (IVBSS) và MIT AVT (Seaman 2022) đều chấm tay toàn bộ cảnh báo trên video. Proxy phanh của comma (cảnh báo không kéo theo phanh ≥ 2 m/s²) không dùng được trên A73: không cảnh báo nào trong 25 lần kéo theo phanh ≥ 2 m/s², trong khi 12 lần được chấm là có nguy hiểm thật (amend 43).

## 2. Mức hiện tại
| Hệ thống | Báo sai |
|---|---|
| openpilot (blog comma 2018, radar + camera) | ~0.04 /h; **0 lần** trên chính 188 segment comma2k19 mình đo (`plan.fcw`, amend 39d) |
| IVBSS xe con | ~0.07 /h (0.21 /100 dặm) |
| Mình, comma2k19 (PC D-d, nhãn radar) | 5.12 /h (CI 2.93–8.32) |
| **Mình, A73 dev (phone, geo_hold, nhãn tay)** | **62 /h** (CI 47.5–79.5); đoạn phố 100056: 53 lần sai / 20 phút |
| Mình, KITTI test (phone) | 1.637 /phút, R 0.823 |

## 3. Nguyên nhân (A73 dev, 62 lần sai, owner xếp nhóm)
- 66% xe ngược chiều hoặc ở bên kia dải phân cách. 27% xe làn bên hoặc ở mép đường. 6% còn lại là xe cắt ngang hoặc mình đang chuyển làn.
- 94% số lần sai là do xe làn khác lọt vào đa giác ego lane, trên đường phố không có dải phân cách. Owner ghi chú: vạch làn vẽ "tùm lum chồng chéo".
- Model làn thầy CLRNet cũng không giải quyết được (amend 46): chỉ loại được 39% lead sai, giữ lại 53% cảnh báo có nguy hiểm thật, và không tìm được ego lane ở khoảng một nửa số frame phố.
- Hiệu chuẩn camera: app đang dùng giá trị mặc định (cx 960, horizon 0.45·h, H 1.5 m). Hiệu chuẩn từ làn ra cx ≈ 1048, H 1.30–1.40 m (amend 47).

## 4. Các biện pháp đã thử
| Amend | Biện pháp | Kết quả |
|---|---|---|
| 41 | S2 chặn theo tốc độ, S3 gia tốc phanh cần thiết, S4 tài xế đang phanh, S5 box phình to | Không biện pháp nào qua gate KITTI. S2 v20 làm R tụt 0.82 → 0.34 |
| 42 / 42b | S6 chặn cảnh báo lặp khi đứng yên (dưới 10 km/h) | KITTI 1.637 → 1.286/phút, nhưng CI ghép cặp [−0.98, 0.00] chưa có ý nghĩa thống kê. comma 5.12 → 2.88/h. Trên A73 chỉ chặn đúng 1 cảnh báo, và đó là cảnh báo có nguy hiểm thật |
| 44 | S3 trên comma, chấm bằng nhãn phanh/radar | Trượt: cảnh báo đúng theo radar giảm 19 → 1 |
| 45 | Từng ngưỡng riêng lẻ (tuổi track, tốc độ khép lại, lệch ngang, khoảng cách) | Không ngưỡng nào chặn được cảnh báo sai mà không mất ít nhất 1 cảnh báo có nguy hiểm thật |
| 47 | Hiệu chuẩn camera + hành lang theo yaw rate | Trượt: mất ≥ 12/36 cảnh báo có nguy hiểm thật |
| 48a–d | Vòng tự động: trung vị vị trí ngang, tốc độ khép lại trong 1 s, kết hợp "khép nhanh và nằm bên trái" | Không đạt mục tiêu 30%. Điểm tốt nhất bỏ 19/62 cảnh báo sai nhưng mất 1/36 cảnh báo có nguy hiểm (luôn cùng một onset) |
| **49 (S9)** | Khép nhanh hơn ego + 9 m/s **và** nằm bên trái > 1 m (hiệu chuẩn, trung vị 1 s) | Replay: bỏ **7/62 cảnh báo sai, 0 cảnh báo đúng**. KITTI không đổi. Đang chờ g1 (122655), g3 (test) |
| 50 | ByteTrack re-track | Trượt: bt bỏ 6 cảnh báo sai nhưng mất 5 cảnh báo có nguy hiểm thật; bt_k bỏ 8 sai, mất 10 |

## 5. Đọc kết quả
- Mọi luật lọc ở tầng cảnh báo chỉ gọt được phần rìa. Tại thời điểm cảnh báo, khoảng cách, TTC và vị trí ngang ước từ camera đơn đều quá nhiễu để tách sai/đúng mà không mất cảnh báo thật.
- Nguồn lỗi nằm ở tầng nhận diện (đường đi ego trên phố không vạch) và ở chuyện chỉ có một camera, không có radar. Nó không nằm ở luật cảnh báo.
- Mỗi bộ dữ liệu có một kiểu lỗi riêng. Trên comma2k19 (cao tốc Mỹ), báo sai tập trung lúc xe đứng yên. Trên A73 (phố Việt Nam), báo sai do chọn nhầm xe ngược chiều hoặc xe làn bên ở 20–60 km/h.
- Giới hạn: nhãn chỉ do một người chấm (chưa làm phần chấm lại 20%). Dev là một buổi lái, một tuyến đường. Tập test A73 chưa chạy.
