# Tín hiệu mới cho S12 (amendment 69)

Ngày 2026-11-26. Nhánh `app/exp-test-20261110`, protocol `docs/reports/app/app_fps_protocol_v1.json` (`amendment_69`, kể cả
`addendum_69d_b`, `result_69a_69b`, `result_69c`, `result_69d`; mỗi số dưới đây có ở đó kèm file nguồn và sha256). Hình trong `v69_assets/`
được vẽ bằng `scripts/phone/a69_charts.py` từ protocol; dữ liệu của từng hình nằm trong CSV cùng thư mục.

## 1. Tóm tắt

- Amendment 68 cho thấy không bộ lọc hình học / động học nào trên box và TTC cải thiện được S12. Amendment 69 thử **4 tín hiệu độc lập với
  box / TTC**, mỗi tín hiệu là một arm trên nền B12 (S0 + S12:m=2), gate đăng ký trước khi có số.
- **Cả 4 đều FAIL:**

| | Tín hiệu | Kết quả chính | Gate |
|---|---|---|---|
| 69a | Bối cảnh bản đồ OSM (số làn, đèn tín hiệu) | S17u bớt 0 / mất 0 (OSM VN chỉ 6 % way có tag `lanes`); S17s mất 5 mối nguy thật | FAIL |
| 69b | Tài xế đã phản ứng (ego đã giảm tốc) | S18 bớt 2 cảnh báo sai, mất 1 mối nguy thật, score −8 | FAIL |
| 69c | Cảnh báo bám đuôi (headway, chỉ hiển thị) | A73 2.0 lần/h ở h 0.6 s (≤ 6 đạt) nhưng CARLA LBRAKE warnable 0/24 | FAIL |
| 69d | Đèn phanh xe trước (classifier train trên CARLA) | F1 bật: CARLA test 0.61, A73 xe hơi 0.21 | FAIL |

- **S12 vẫn là default, không đổi gì trên app.** Không arm nào được port lên phone.
- Điều đáng ghi cho luận văn: cảnh báo bám đuôi là tín hiệu duy nhất báo được sớm (≈ 6.4 s trước va chạm) ở ca bám sát (gap 8 m), nơi TTC
  không làm được; gate đã đăng ký lại chấm trên các ca gap 20 m, nơi nó không thể bật (lỗi thiết kế gate, ghi lại, không sửa sau khi có số).

## 2. Phương pháp chung

- Nền **B12**, replay `warn_rules_replay.py` trên 11 đoạn A73 test (2.98 h, nhãn của owner), chấm LOSO như amendment 68: score = cảnh báo
  sai bớt − 10 × mối nguy thật mất > 0, và không đoạn held-out nào mất ≥ 2. Ở 69a/69b không có cụm cảnh báo mới chưa có nhãn, nên cận bi
  quan và lạc quan trùng nhau.
- Mỗi arm đổi đúng một thứ; tham số chọn bằng LOSO; không nới gate sau khi có số.

## 3. 69a — bối cảnh bản đồ OSM (S17u, S17s)

- `scripts/phone/osm_context.py` (pyosmium, file OSM Việt Nam offline, không gửi GPS ra ngoài) → `road2.csv` mỗi run: `lanes`, `two_way`,
  `maxspeed`, khoảng cách tới đèn tín hiệu / nút giao phía trước.
- Độ phủ dữ liệu là giới hạn chính: trong khu vực chạy có 63 763 way, chỉ 4 075 (6 %) có tag `lanes`; đường hai chiều ≥ 3 làn chỉ xuất hiện ở
  2 / 11 đoạn.
- **S17u** (chặn xe ngược chiều trên đường hai chiều nhiều làn): bớt 0, mất 0, score 0 → FAIL (không có gì để chặn).
- **S17s** (chặn onset khi gần đèn đỏ, tốc độ thấp): bớt 0, mất 5 (đoạn tệ nhất mất 2), score −50 → FAIL. Onset gần đèn tín hiệu ở tốc độ
  thấp trên A73 là mối nguy thật (xe phía trước dừng đột ngột), không phải cảnh báo phiền.

## 4. 69b — tài xế đã phản ứng (S18, S4)

- **S18**: chặn onset mới khi gia tốc dọc trung bình của ego trên [t − W, t] ≤ −a và ≥ 70 % mẫu đang giảm tốc (W 0.5 / 1.0 s,
  a 0.5 / 1.0 / 1.5 m/s²). Kết quả: bớt 2, mất 1, score −8 → FAIL. Tài xế đã phanh không có nghĩa mối nguy đã qua.
- **S4** (phanh tức thời, lần đầu đo trên A73): bớt 0, mất 0, score 0 → FAIL.

## 5. 69c — cảnh báo bám đuôi (mức hiển thị riêng, không còi)

- Headway = range / v_ego của lead trong hành lang, chỉ khi ego > 30 km/h, giữ ≥ 1.0 s mới bật; h ∈ {0.6, 0.8, 1.0} s
  (`scripts/phone/headway_tier.py`). Không đổi mức 1 / còi.
- Gate (owner): A73 ≤ 6 lần/giờ VÀ ≥ 80 % ca CARLA LBRAKE warnable có cảnh báo đang bật ≥ 1.2 s trước va chạm.

| h (s) | A73 lần/giờ | CARLA gap 8 m | gap 12 m | gap 20 m (warnable, gate) |
|---|---|---|---|---|
| 0.6 | 2.01 | 4/24 | 0/24 | 0/24 |
| 0.8 | 7.05 | 16/24 | 4/24 | 0/24 |
| 1.0 | 12.42 | 21/24 | 16/24 | 0/24 |

- LOSO chọn h 0.6 ở 11/11 fold → A73 held-out 2.01 /h (đạt), CARLA 0/24 (trượt) → **FAIL**.
- Ở gap 20 m, headway lúc chạy 50 km/h ≈ 1.41 s, lớn hơn mọi h, nên cảnh báo không thể bật trên đúng tập mà gate dùng. Ở gap 8 m nó bật
  sớm ≈ 6.4 s (trung vị) trước va chạm. h 0.8 / 1.0 vượt trần 6 lần/giờ của owner.

![69c headway](v69_assets/a69c_headway.png)

## 6. 69d — đèn phanh xe trước

- **Dữ liệu train:** tự tạo bằng CARLA 0.9.16. `carla_fcw_capture.py` bật `Brake | Position` khi xe trước phanh và ghi `lead_brake_light`
  (nhãn tự động, không vướng license dataset). Capture test 72 episode (CCRb + MOTOb, Town04) và train 240 episode (xe trước chạy theo,
  phanh nhẹ / không phanh). Crop = box chiếu từ vị trí GT, 96 px, chia theo episode.
- **Dữ liệu test thật:** 149 crop lead trên A73 do owner gán (bật / tắt / không rõ), chỉ để test: 146 dùng được (34 bật, 112 tắt).
- **Addendum 69d-b (đăng ký trước khi có F1):** thử riêng cho thấy CARLA không render đèn phanh trên xe 2 bánh: độ đỏ đuôi xe Yamaha
  5.88 → 5.88 (trưa) / 7.44 → 7.59 (đêm), Harley 6.77 → 6.78 / 8.39 → 8.49, ngang xe đối chứng không có đèn (Vespa); xe hơi Tesla
  5.94 → 6.55 / 6.18 → 9.47. Mọi blueprint 2 bánh báo `has_lights = False`. Vì vậy chỉ train / chấm trên xe hơi; ngưỡng gate giữ nguyên.
- **Model:** YOLO11n-cls 96 px, seed 17, 30 epoch (val top-1 0.952).

| Tập | n | Bắt đúng | Báo nhầm bật | Sót | Đúng tắt | Precision | Recall | F1 bật | Gate |
|---|---|---|---|---|---|---|---|---|---|
| CARLA test, xe hơi | 1911 | 468 | 602 | 3 | 838 | 0.44 | 0.99 | **0.61** | ≥ 0.90 FAIL |
| A73, xe hơi | 73 | 2 | 2 | 13 | 56 | 0.50 | 0.13 | **0.21** | ≥ 0.80 FAIL |
| A73, xe 2 bánh (mô tả) | 73 | 5 | 9 | 14 | 45 | 0.36 | 0.26 | 0.30 | — |

- Recall A73 xe hơi 2/15, khoảng tin cậy 95 % (Wilson) 0.04–0.38.
- Đọc kết quả: trên val (cùng loại cảnh với train) model đúng 95 %, nhưng sang cảnh phanh gấp trên cao tốc của tập test nó gọi "bật" cho
  602 / 1440 crop đèn tắt → model học đặc trưng của cảnh, không học được chính đèn phanh. Đèn phanh CARLA ban ngày rất yếu (độ đỏ tăng
  < 1 đơn vị), nên sang ảnh thật thì gần như không bắt được (sim-to-real gap). Arm BL (nâng mức 1 lên còi khi đèn phanh bật) không chạy.

![69d brake light](v69_assets/a69d_brake_light.png)

## 7. Hạn chế

- OSM Việt Nam thiếu tag số làn; mọi tín hiệu dựa trên số làn bị giới hạn bởi độ phủ bản đồ chứ không phải bởi thuật toán.
- Tập A73 test nhỏ (11 đoạn, 2.98 h, 87 mối nguy thật); 69d chỉ có 15 crop xe hơi đèn bật trên A73 nên F1 dao động rộng.
- Gate 69c đo trên ca gap 20 m, nơi tín hiệu headway không thể bật; kết quả ở gap 8 / 12 m chỉ là mô tả.
- CARLA 0.9.16 không có đèn phanh cho xe 2 bánh; đèn phanh xe máy — loại xe chính ở Việt Nam — chưa được kiểm.
- Một seed cho classifier đèn phanh; khoảng cách giữa val 0.95 và test 0.61 lớn hơn nhiều so với biến động seed thông thường.

## 8. Hướng tiếp theo (chưa đăng ký)

- Đèn phanh: cần dữ liệu thật có nhãn (không phải CARLA) cho cả xe hơi và xe máy, ban ngày; hoặc tín hiệu thời gian (độ đỏ đuôi xe tăng
  đột ngột giữa các khung) thay cho classifier một khung.
- Cảnh báo bám đuôi: nếu dùng, gate cần chấm trên ca bám sát (gap 8–12 m) và giới hạn tần suất trên A73; đây là amendment mới, không phải
  sửa 69c.

## 9. File và commit

| Việc | File |
|---|---|
| Đăng ký 69 / 69d-b / kết quả | `app_fps_protocol_v1.json` (commit `56893ee` addendum 69d-b, `22e82dc` result_69d) |
| 69a | `scripts/phone/osm_context.py`, `warn_rules_replay.py` (S17u / S17s), `a69_grid.py`, `a69_score.py` |
| 69b | `warn_rules_replay.py` (S18) |
| 69c | `scripts/phone/headway_tier.py` |
| 69d | `scripts/phone/brake_light_data.py`, `brake_light_train.py`, `brake_light_label_page.py`; capture `scripts/risk/carla_fcw_capture.py` (nhánh `carla/a65-imminent`, `e600811`) |
| Hình | `scripts/phone/a69_charts.py` → `v69_assets/` |
| Dữ liệu ngoài git | `E:/week_runs/a69/`, `F:/carla_imm/cap_bl_*`, `F:/a69_bl/` (crop, model `runs_car/bl_seed17/weights/best.pt` sha256 `6af35b31…19450`, thử xe máy) |
