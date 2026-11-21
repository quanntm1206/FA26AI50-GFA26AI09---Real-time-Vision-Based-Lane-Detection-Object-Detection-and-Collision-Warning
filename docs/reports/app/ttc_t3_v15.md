# Amendment 15: TTC T3 (EKF-h + KLT) kết hợp ekf_h, kết quả NO-GO ở gate PC KITTI

Đăng ký: `app_fps_protocol_v1.json` amendment_15 (commit e68ba8a), đăng ký trước khi có số.

## Bước 2: PC KITTI
- Dữ liệu: 21 chuỗi, range v2m, D1 + ByteTrack.
- Run dùng: `v2m_filter` (utc 143808Z) và `v2m_math` (utc 165535Z), join theo frame + track. Box khớp ở mọi chuỗi (`box_mismatch_seqs: []`).
- Level của mọi luật được tính lại bằng cùng một hàm (`v13_replay.level_of`: on40, tiếp cận > 0.5 m/s, 2.7 / 1.5 s).
- Script `scripts/eval/v15_combine.py`, chấm bằng `kitti_replay_score.py`. Kết quả lưu ở `D:/FA26AI71_d4/out/amend15/kitti_pc_rules.json`.

| luật | TTC MAE s | coverage | FCW P | FCW R | cảnh báo sai/phút | bỏ lỡ / sự kiện | CI ΔTTC MAE |
|---|---|---|---|---|---|---|---|
| R0 = ekf_h | 0.645 | 0.733 | 0.842 | 0.583 | **0.60** | 3 / 21 | — |
| R1 = T3 | **0.596** | 0.742 | 0.862 | 0.649 | 0.68 | 4 / 21 | [−0.077; −0.016] |
| R2 = min(T3, ekf_h) | 0.613 | 0.756 | 0.818 | **0.659** | 0.83 | 3 / 21 | [−0.046; −0.013] |
| R3 = T3, gần ≤ 15 m thì ekf_h | 0.637 | 0.744 | 0.843 | 0.611 | 0.68 | 4 / 21 | [−0.025; +0.010] |

Áp gate PC KITTI:
- Cảnh báo sai/phút phải ≤ R0. Cả R1, R2, R3 đều **trượt** (0.68 / 0.83 / 0.68 so với 0.60).
- Recall và TTC MAE thì cả ba đều đạt.
- Mỗi luật trượt 1 gate nhưng vượt từ +13 % trở lên, quá ngưỡng 5 % của 12c.

Theo luật chọn đăng ký trước: **không có luật nào qua, nên dừng**. Không chạy A73 replay, không port Kotlin, không chạy phone KITTI hay ABBA. Kiro đã bị dừng trước khi viết dòng code nào.

## Diễn giải
- T3 cho TTC chính xác hơn (MAE giảm 0.05 s, CI hoàn toàn < 0) và recall FCW cao hơn.
- Nhưng khi đi qua cùng một luật cảnh báo (on40, không hysteresis), T3 sinh **nhiều cảnh báo sai hơn** ekf_h.
- Ở amendment 14, số "cảnh báo sai 1.35 → 1.13 / phút" là level do chính pipeline của Khang tính (có hysteresis riêng, không có on40), nên không so được với luật cảnh báo của app.
- Như vậy, ưu thế của T3 về cảnh báo sai ở a14 nằm ở luật cảnh báo, không nằm ở chính TTC.
- Bài học: phải so mọi biến thể qua cùng một luật cảnh báo của app ngay từ bước đầu. Amendment 15 đã làm đúng như vậy.

## Giữ lại
- `scripts/eval/v15_combine.py` (+ test).
- `scripts/phone/make_t3_golden.py` và các fixture T3 tổng hợp (`androidTest/assets/t3_golden/`, `testProto/resources/t3_unit.json`), không chứa ảnh dataset.
- Spec port: `D:/FA26AI71_pipe/kiro/T3_PORT_SPEC.md`, ngoài repo.
- App không đổi.

## Hướng tiếp theo có thể làm (chưa đăng ký)
Điểm yếu thật của app là FCW trên phone KITTI: P 0.44, 2.69 cảnh báo sai/phút với luật của app. Cần phân tích nguồn cảnh báo sai trước khi đổi TTC:
- lead chọn sai (GeoCorridor khi không có lane);
- vật đứng yên hoặc ngược chiều;
- TTC dao động quanh ngưỡng.
Ví dụ: chia 2.69 cảnh báo sai/phút theo từng nguyên nhân trên run `D14base_`.
