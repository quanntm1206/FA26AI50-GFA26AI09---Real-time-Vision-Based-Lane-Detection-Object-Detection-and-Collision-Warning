# Cải tiến S12 và đánh giá va chạm CARLA (amendment 59 step 7, 64–68)

Ngày 2026-11-25. Nhánh `app/exp-test-20261110`, protocol `docs/reports/app/app_fps_protocol_v1.json` (mỗi số dưới đây có trong
`amendment_59 … amendment_68` kèm file nguồn và sha256). Hình trong `s12_v68_assets/` được vẽ bằng `scripts/phone/a68_charts.py`
từ các CSV cùng thư mục. Video ở `F:/a68_media/` (không commit, xem mục 8).

## 1. Tóm tắt

- **S12 là default** của app từ commit `b7589a2` (quyết định của owner). S12 chặn onset cảnh báo của xe chạy ngược chiều trên đường có
  dải phân cách (bảng đường OSM offline, khu vực TP.HCM). Trên 11 đoạn A73 test (2.98 h, nhãn của owner):
  - cảnh báo mức ≥ 1 sai: **26.2 → 24.2 /h**, không mất mối nguy thật nào (0/87);
  - còi sai: **9.75 → 8.40 /h** (−14 %), ca imminent vẫn bắt 1/1.
- **Không cách sửa nào của amendment 59–67, và cả hành lang chọn lead đã hiệu chuẩn (H1), cải thiện được S12.** Tất cả đều FAIL ngay cả
  khi coi mọi cảnh báo chưa có nhãn là "không sai" (cận lạc quan). Lý do chung: cách nào bớt được cảnh báo sai cũng làm mất ≥ 5 mối nguy
  thật (luật chấm: mất 1 mối nguy = trừ 10 điểm).
- **Va chạm CARLA (324 episode, 123 warnable):** với ngưỡng TTC 2.7 / 1.5 s, app báo trước va chạm khoảng 1.0 s (mức 1) / 0.65 s (còi) khi
  xe trước phanh gấp; kể cả oracle biết TTC thật cũng chỉ 1.4 / 1.0 s. Gate G1/G2/G3 0/123 (PC và phone). Sửa đường chân trời (66b)
  làm ca xe lộ ra đột ngột báo sớm hơn 0.3 → 1.0 s. S12 không tác dụng trong CARLA (không có GPS) — kết quả trùng 66b 336/336.
- **Kết luận cho luận văn:** với camera đơn trên điện thoại, giới hạn đang nằm ở thiết kế ngưỡng TTC và ở việc mọi tín hiệu báo sớm hơn
  (ETTC, CAMP, nới ngưỡng) đều tăng cảnh báo sai trên giao thông Việt Nam gấp 1.6–8 lần.

![S0 vs S12](s12_v68_assets/a68_s0_vs_s12.png)

## 2. Pipeline hiện tại (default)

| Khâu | Cấu hình |
|---|---|
| Detector | D-d, YOLO11n TFLite 544×960 fp16, GPU |
| Lane | UFLDv2 student `ufldv2s800_a13d2_htp` (Hexagon HTP) |
| Khoảng cách / TTC | `v2m` / `ekf_h` (EKF trên tỉ lệ box) |
| Cổng | `on40` (≤ 40 m, bỏ closing > 25 m/s) |
| Lead | `geo_hold` |
| Mức cảnh báo | TtcHysteresis: mức 1 TTC ≤ 2.7 s, mức 2 (còi) ≤ 1.5 s |
| Chặn onset | **S12** (m = 2), bảng `osm_divided_hcm.bin` |
| Tốc độ | ~12.1 Hz trên A73 chạy pin (ABBA amendment 59) |

## 3. Phương pháp (amendment 68)

- Nền **B12 = S0 + S12:m=2**, replay `warn_rules_replay.py` trên 11 run A73 (`a58/t11/runs`), đúng đầu vào của amendment 59.
- Mỗi arm đổi **một** thứ trên B12; lưới tham số được chọn bằng leave-one-segment-out (LOSO): chọn trên 10 đoạn, chấm đoạn còn lại.
- Gate (đăng ký trước, commit `5ed03c5`): score = cảnh báo sai bớt − 10 × mối nguy thật mất > 0, và không đoạn nào mất ≥ 2 mối nguy;
  arm đổi còi thêm: còi sai/h ≤ 1.10 × B12 và không bắt hụt ca imminent.
- Cảnh báo mới chưa có nhãn (272 cụm): chấm hai lần — bi quan (tính là sai) và lạc quan (tính là không sai). Vì nhãn không thể trả lại một
  mối nguy đã mất, và mọi arm đều FAIL cả ở cận lạc quan, việc gán nhãn thêm không đổi được kết luận nào.
- H1 (hành lang hiệu chuẩn): chọn lại lead bằng mirror Python của LeadSelector / LeadHold. Mirror không có lane chỉ tái tạo 56 % lead
  của app (vì A73 chạy có lane) → dùng mirror có lane (`geo_hold_lanes_replay.py`), khớp app 99.98 % (addendum 68a).

## 4. Kết quả trên A73 (LOSO held-out, so với B12: 24.2 sai/h, 87 mối nguy thật)

| Arm | Nguồn | Sai/h (bi quan) | Bớt (bi quan / lạc quan) | Mối nguy mất | Score (bi quan / lạc quan) | Gate |
|---|---|---|---|---|---|---|
| H1m | hành lang hiệu chuẩn (bộ cố định) | 24.9 | −2 / 10 | 5 | −52 / −40 | FAIL |
| H1s | hành lang hiệu chuẩn (theo đoạn) | 26.2 | −6 / 10 | 5 | −56 / −40 | FAIL |
| R13 | S13 range persistence | 11.4 | 38 / 38 | 24–25 | −202 / −212 | FAIL |
| R14 | S14 standstill launch | 21.8 | 7 / 7 | 5 | −43 / −43 | FAIL |
| R15 | S15 track trẻ ở xa (61) | 21.5 | 8 / 8 | 5 | −42 / −42 | FAIL |
| R16 | S16 miss distance (63) | 11.8 | 37 / 38 | 32 | −283 / −282 | FAIL |
| RE | ETTC (66a) | 55.1 | −92 / −1 | 9–11 | −202 / −91 | FAIL |
| RC | CAMP 3-tier (67) | 44.4 | −60 / 1 | 11–13 | −170 / −129 | FAIL |
| RT | còi chỉ khi a_req ≥ A (64) | — | — | — | LOSO chọn I0 ở 11/11 fold = không đổi | (pass rỗng) |

Còi (held-out): B12 8.40 /h; RE 15.46 /h; RC 37.3 /h (giới hạn 9.24) → FAIL.

![arms](s12_v68_assets/a68_arms_tradeoff.png)

Đọc biểu đồ: mọi arm nằm phía trên đường score = 0 (mất mối nguy quá nhiều so với số cảnh báo sai bớt được). Hai bộ lọc mạnh nhất
(S13, S16) bớt được ~38 cảnh báo sai (một nửa) nhưng mất 24–32 mối nguy thật.

## 5. Va chạm mô phỏng CARLA (amendment 65–67, 68)

- 336 episode (Town04 highway + Town01/02/05 người đi bộ), 324 valid, 324 đâm thật; 123 warnable (≥ 2 s từ lúc có mối nguy tới lúc đâm).
- G1 = còi trước va chạm ≥ 1.2 s, G2 = mức 1 ≥ 2.0 s, G3 = phanh 1.2 s sau còi tránh được (pass-2 CARLA): **0/123 ở mọi cấu hình**.

![carla](s12_v68_assets/a68_carla_lead.png)

| | LBRAKE mức 1 / còi | REVEAL mức 1 / còi |
|---|---|---|
| Oracle (TTC thật, cùng ngưỡng) | 1.4 / 1.0 s | 2.3 / 1.45 s |
| 65 (chân trời = tâm ảnh) | 1.0 / 0.65 s | 0.3 / 0.3 s |
| 66b = S12 default (chân trời đúng) | 1.0 / 0.65 s | **1.0 / 0.9 s** |
| CAMP C1 | 1.3 / 1.3 s | 1.0 / 0.95 s |

- Phone (65, 123 clip, 18 cụm, chạy pin): báo trước 1.0 / 0.6 s (LBRAKE), 0.4 / 0.4 s (REVEAL); thời điểm còi khớp PC ±0.3 s ở 13/13 ca
  nhưng số ca LBRAKE được cảnh báo lệch 13 vs 8 (parity FAIL, do PC chọn lead khác app).
- Người đi bộ: detector chỉ thấy walker CARLA ở 11/32 ca warnable (Town01); phần lớn là khác biệt mô phỏng–thực tế. Theo owner, tình huống
  này ít gặp ở VN nên ưu tiên thấp.

## 6. Phone và quy trình đổi default của S12

- ABBA 4 lượt trên đoạn 084053 (chạy pin, nhiệt 0): frame Hz bật/tắt 0.992, nhiệt pin ≤ 34.7 °C (PASS); cảnh báo sai B 8.0 vs A 7.5 và
  mối nguy bắt được B 1.5 vs A 2.0 (FAIL). Lượt B_r1 S12 chặn 0 lần mà vẫn hụt 1 mối nguy, hai lượt A chênh 4 vs 11 cảnh báo sai →
  dao động giữa các lần chạy lớn hơn tác dụng của S12. Owner quyết định đặt S12 làm default (ghi rõ FAIL, không có video A/B).
- Amendment 68 không có arm thắng nên không có port / ABBA mới (đúng luật đã đăng ký).

## 7. Giới hạn

- Một người gán nhãn (owner); các đoạn dev/test đã được nhìn ở các amendment trước.
- CARLA: một model ego, actor theo kịch bản, map Town04 thay cho Town13 (Town13 chưa cài, addendum 65a); ảnh mô phỏng → kết quả nhận
  thức (người đi bộ, khoảng cách xe máy) là cận dưới.
- S12 chỉ có tác dụng trong vùng bảng OSM TP.HCM; ngoài vùng đó app chạy như S0.
- Tham số CAMP lấy nguyên từ báo cáo Mỹ 2003 (xe con, đường thử), không fit lại cho VN.

## 8. Media (F:/a68_media, kèm `README.md`, `videos.json`, `stills/`)

| File (H.264) | Nội dung |
|---|---|
| `a73_ab_S0_vs_S12_084053_h264.mp4` | A73 thật, đoạn 558–575 s: trái S0 (ABBA A_r1), phải S12 (B_r2) quanh 4 lần S12 chặn xe ngược chiều |
| `carla_REVEAL_…_h264.mp4` | Xe lộ ra đột ngột: trái chân trời = tâm ảnh (65), phải chân trời đúng (66b / default) |
| `carla_LBRAKE_…_h264.mp4` | Xe trước phanh gấp (gap 20 m, 8 m/s²) |
| `carla_CUTIN_…_h264.mp4` | Xe máy cắt đầu 6 m |
| `carla_PED_…_h264.mp4` | Người đi bộ băng ra (20 km/h) |

Video CARLA phát đúng thời gian thực (10 Hz, mỗi frame 0.1 s). Overlay: box lead đỏ, khoảng cách / TTC, banner SAFE / WARNING / DANGER.

## 9. Tái lập

```
# A73 grid + chấm (WSL)
python scripts/phone/a68_grid.py --out /mnt/e/week_runs/a68/replay --workers 6
cd scripts/phone && python a68_score.py --replay /mnt/e/week_runs/a68/replay --out /mnt/e/week_runs/a68/score
python a68_optimistic.py --score /mnt/e/week_runs/a68/score
# CARLA (WSL): scripts/carla/run_imm_pipeline.sh (HORIZON_Y=326.46 cho 66b), E:/week_runs/a68/carla_b12.py
# Hình
python scripts/phone/a68_charts.py --out docs/reports/app/s12_v68_assets
```

Commit chính: 65 `4489b49`–`2b7ef0b`, 66 `67ea141`–`e0ed0ba`, 67 `216295e`–`41a13f2`, S12 ABBA `60b8207`–`bf81d2d`,
S12 default `b7589a2`, 68 `5ed03c5`–`de05a44`.

## 10. Hướng tiếp

1. Tín hiệu báo sớm không dựa vào đạo hàm TTC: phát hiện đèn phanh xe trước (cần model + nhãn A73).
2. Cảnh báo bám đuôi (headway) chỉ hiển thị cho tình huống xe trước phanh gấp ở cự ly gần — đo tần suất trên A73 trước.
3. Muốn đo được hiệu ứng nhỏ như S12 trên phone: ABBA trên nhiều đoạn hơn (≥ 2 đoạn × 8 lượt).
