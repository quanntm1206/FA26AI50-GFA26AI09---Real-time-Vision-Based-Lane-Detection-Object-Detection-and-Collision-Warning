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

## Phân tích cảnh báo sai FCW trên phone KITTI (2026-11-22, chỉ đọc, `scripts/phone/kitti_false_warnings.py`)
- Run phân tích: `D14base_`, 16 clip, D-d + v2m / ekf_h, **`ttc_gate` off**. Tổng 23 cảnh báo sai trong 8.55 phút, tức 2.69 / phút, khớp đúng với scorer.
- Định nghĩa cảnh báo sai giống `kitti_replay_score.metrics`. Bảng gốc lưu ở `D:/FA26AI71_d4/out/amend15/fw_phone_base.json`.

| nguyên nhân | số | / phút | chi tiết |
|---|---|---|---|
| Mục tiêu xa > 50 m, box ≤ 21 px, không khớp GT | **8** | 0.94 | range 55–105 m. Phần lớn là xe bị che (occ 2) hoặc không có nhãn. Gate on40 (≤ 40 m) sẽ chặn hết |
| TTC sai trên vật thật trong hành lang (GT TTC > 2.7 s) | **8** | 0.94 | 5/8 là pedestrian hoặc rider ở 5–20 m: GT TTC 2.9–8.8 s, phone 0.0–2.6 s. TTC theo scale box của người đi bộ dao động. 3/8 là xe ở 25–35 m |
| Box khớp kém một vật có nhãn (IoU 0.41–0.51) | 4 | 0.47 | xe bị che hoặc cyclist. Nằm sát ngưỡng ghép IoU nên có thể là lỗi chấm, không hẳn cảnh báo sai |
| Box khớp rất kém (IoU 0.06–0.14) ở 30 m | 2 | 0.23 | box detector sai hoặc gộp 2 vật |
| Lead ngoài hành lang (\|X\| = 4.8 m) | 1 | 0.12 | GeoCorridor chọn nhầm |

- Không có trường hợp vật đứng yên hay đang đi xa (`gt_not_closing` 0). Chỉ 2/23 cảnh báo kéo dài ≤ 1 frame.
- Ước lượng offline: bỏ 8 onset > 40 m (gate on40) thì còn khoảng 15 cảnh báo sai, tương đương **1.75 / phút** (−35 %).
  - Đây chỉ là ước lượng. Muốn biết thật thì phải chạy lại phone KITTI với `ttc_gate=on40`, vì on40 còn có điều kiện history ≥ 1 s và tiếp cận ≤ 25 m/s.

### Cấu hình của app khi người dùng mở lên
- Khi mở app bình thường, RunConfig là range `app`, TTC `app` (`RunConfig()`, có thể đổi trong dialog cài đặt), còn `FpsConfig.ttcGate` mặc định `"off"`.
  - Vì `AppDefaults.interactiveFps()` không đặt `ttcGate`.
- Mọi ABBA trên A73 từ amendment 10 trở đi chạy S7 headless: v2m / ekf_h / on40.
- **Như vậy cấu hình đã đo và tối ưu (S7) chưa phải cấu hình người dùng chạy khi mở app.** Amendment 10 có ghi "Default chưa đổi", cần chạy xác nhận lặp đảo thứ tự trước khi đổi.

### Đề xuất (chưa đăng ký, cần owner chốt)
1. Chạy lại phone KITTI với S7 đầy đủ (`ttc_gate=on40`) để có baseline FCW đúng cấu hình. Chạy bằng pin, khoảng 15 phút.
2. Xác nhận S7 làm default theo amendment 10: chạy ABBA đảo thứ tự S0/S7, rồi owner duyệt video.
3. Pedestrian và rider chiếm 5/8 lỗi TTC trên vật thật. Có thể đăng ký một luật riêng cho lớp VRU, ví dụ yêu cầu TTC ổn định ≥ N frame hoặc ngưỡng chặt hơn, rồi chấm trên KITTI (có pedestrian) trước khi lên phone.

## Đề xuất bước 1: chạy phone KITTI với `ttc_gate=on40` (2026-11-22 00:46, pin 90 → ?, không cắm USB)
- Run `D15on40_`, 16 clip. Chỉ khác `D14base_` ở `ttc_gate=on40`; `headless.json` xác nhận 16/16 run có `"ttc_gate": "on40"`.
- Chấm cặp bằng `kitti_replay_score.py`. Kết quả ở `D:/FA26AI71_d4/out/amend15/kitti_phone_on40.json`, phân loại lại ở `fw_phone_on40.json`.

| | gate off (`D14base_`) | **on40 (`D15on40_`)** |
|---|---|---|
| TTC MAE s | 0.628 | 0.628 |
| FCW precision | 0.438 | **0.517** |
| FCW recall | 0.709 | 0.709 |
| Cảnh báo sai/phút | 2.69 | **1.64 (−39 %)** |
| Sự kiện bị bỏ lỡ | 2 / 10 | 2 / 10 |
| CI95 ΔF1 FCW (bootstrap theo chuỗi) | — | **[+0.023; +0.145]** |

- Phân loại 14 cảnh báo sai còn lại:
  - no_gt 6, chỉ còn mục tiêu ≤ 40 m: chủ yếu là box khớp sát ngưỡng IoU, hoặc box sai;
  - TTC sai trên vật thật 7 (pedestrian / rider 7/14 theo lớp);
  - ngoài hành lang 1.
- Kết luận: on40 cắt hết cảnh báo sai ở xa, không mất recall, F1 tăng có ý nghĩa thống kê. Kết quả này ủng hộ việc dùng S7 (có on40) làm cấu hình mặc định.
- Việc này cần owner chốt: amendment 10 yêu cầu ABBA đảo thứ tự S0/S7 và owner duyệt video trước khi đổi default.
- Nguồn lỗi lớn nhất còn lại là **TTC của người đi bộ / người đi xe ở 5–20 m**.
