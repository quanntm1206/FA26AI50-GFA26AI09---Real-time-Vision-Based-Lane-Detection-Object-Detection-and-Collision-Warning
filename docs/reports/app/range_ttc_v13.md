# Amendment 14: depth / TTC v13 của Khang trên KITTI (PC + phone) và clip A73

Đăng ký: `app_fps_protocol_v1.json` amendment_14 (commit 29c3768), commit trước khi có số liệu nào.

Code dùng:
- Khang: `ADAS_Pipeline_v1` @016c4d1 (`pipeline/dev-math-vs-model-20261121`) và `Distance_TTC_v2` @856e08c (`ttc/dev-oxs-v13-20261121`). Bundle `results/v13_deploy`.
- Material: Drive `Pipeline-material`, sha256 58/58 OK.
- Repo này: `scripts/eval/v13_rows_to_tracks.py`, `scripts/phone/v13_replay.py`, `scripts/phone/kitti_replay_score.py`.

## Bước 2: PC, full pipeline trên 21 chuỗi KITTI Tracking training (D1 YOLOv8s + ByteTrack, GPU WSL)
Chấm bằng `kitti_replay_score.py`: cùng GT, cùng matcher và scorer như phone. CI95 là hiệu so với v2m/filter, bootstrap theo chuỗi (2000 lần, seed 17).
- `kitti_pc5.json` tại `D:/FA26AI71_d4/out/amend14/`.
- KITTI đã được dùng nhiều lần ở các báo cáo trước, nên kết quả chỉ mang tính mô tả.

| range / TTC | AbsRel | TTC MAE s | coverage | FCW P | FCW R | cảnh báo sai/phút | CI ΔAbsRel | CI ΔTTC |
|---|---|---|---|---|---|---|---|---|
| v2m / filter (= app) | 0.0934 | 0.645 | 0.733 | 0.655 | 0.621 | 1.35 | — | — |
| math (D5) / filter | **0.0875** | 0.643 | 0.732 | 0.654 | 0.645 | 1.43 | [−0.0135; −0.0005] | [−0.0046; +0.0023] |
| math / math (D5 + T3) | 0.0875 | **0.595** | 0.742 | **0.679** | **0.711** | **1.13** | [−0.0135; −0.0005] | [−0.0768; −0.0169] |
| model (L1) / math | 0.0876 | 0.596 | 0.742 | 0.671 | 0.697 | 1.20 | [−0.0177; +0.0058] | [−0.0767; −0.0157] |
| model / model (L1 + OX-M) | 0.0876 | 0.739 | 0.695 | 0.542 | 0.616 | 1.95 | [−0.0177; +0.0058] | [−0.0022; +0.2403] |

Latency median trên GPU: ms_range_ttc_corridor = 0.19 ms (v2m/filter) và 6.8 ms (math/math).

## Bước 2b: phone, baseline trên 16 clip KITTI
App hiện tại: D-d 544x960_fp16_dd + v2m / ekf_h, group B, every_frame. Kết quả lưu trong `kitti_phone_base.json`.

| AbsRel | TTC MAE s | coverage | FCW P | FCW R | cảnh báo sai/phút | cảnh báo bị bỏ lỡ |
|---|---|---|---|---|---|---|
| 0.0905 | 0.628 | 0.733 | 0.438 | 0.709 | 2.69 | 2 / 10 |

- AbsRel theo lớp: Car 0.078, Pedestrian 0.070, Truck 0.146, Van 0.198, Cyclist 0.254.
- Lead trên phone là GeoCorridor (không có lane trong group B). Ở PC, lead là đối tượng in_path gần nhất theo corridor lane.
- Vì khác định nghĩa lead, FCW P/R của phone và PC không so trực tiếp với nhau được. Range và TTC thì so được.

## Bước 3: replay trên clip A73 130656 (box của run phone D13 arm A, 316–898 s, nhãn a12)
Mọi biến thể dùng chung một luật cảnh báo trong `v13_replay.py`:
- ttc_gate on40;
- mức theo TTC: ≤ 2.7 s là cảnh báo, ≤ 1.5 s là nguy hiểm;
- tốc độ tiếp cận > 0.5 m/s;
- không có hysteresis hay LeadHold.

Vì vậy chỉ so các biến thể với nhau. Dòng `phone` dùng range và TTC mà app đã log.

| run | biến thể | onset (s) | nhãn | real 560 | jitter range lead p50 |
|---|---|---|---|---|---|
| A1 | phone (v2m / ekf_h) | 492.1, 560.6 | unlabelled, real | ✓ | 0.43 % |
| A1 | **d5_ekfh** (D5 + TTC app) | 492.1, 560.6 | unlabelled, real | ✓ | **0.34 %** |
| A1 | d5_t3 | 492.1, 874.8 | unlabelled, **false** | ✗ | 0.34 % |
| A1 | l1_t3 | 492.1 | unlabelled | ✗ | 0.90 % |
| A1 | l1_oxm | 492.9 | unlabelled | ✗ | 0.90 % |
| A2 | phone | 367.5, 874.6 | unlabelled, false | (A2 không có) | 0.55 % |
| A2 | **d5_ekfh** | 874.6 | false | (A2 không có) | **0.40 %** |

- T3 bỏ lỡ cảnh báo 560 s. Đây là cảnh sát ngưỡng: lead ở 11 m, box cao 156 → 194 px trong 0.7 s, TTC theo tốc độ nở box khoảng 3.0–3.2 s. Range v2m của phone giảm nhanh hơn nên ra khoảng 2.6 s.
- Ở tầm gần, D5 cho range xa hơn v2m khoảng 1.5 m. A73 không có GT nên chưa biết bên nào đúng.

## Áp luật amendment 14
- **TTC: giữ `ekf_h`.**
  - T3 tốt hơn trên KITTI: MAE 0.645 → 0.595 s, CI hoàn toàn < 0.
  - Nhưng luật cũng yêu cầu ở bước 3 "real ≥ ekf_h", và T3 trượt (A1: real 0 < 1; d5_t3 còn thêm false 874.8).
- **Depth: chọn D5.**
  - L1 không hơn D5 trên KITTI (0.0876 so với 0.0875), nên loại L1.
  - D5 hơn v2m trên KITTI: CI [−0.0135; −0.0005].
  - D5 không thêm cảnh báo sai ở bước 3 (A1 giữ real 560, A2 không thêm false), jitter thấp hơn.
- Bước tiếp theo:
  - port D5 sang Kotlin (range `d5`) và kiểm parity;
  - chạy lại phone trên 16 clip KITTI (bước 5b);
  - ABBA A73 (bước 6).
- Hạn chế:
  - Bước 3 chỉ có 2 run (A1, A2) và 1 cảnh có nhãn real.
  - Kết quả "T3 trượt" dựa trên 1 cảnh sát ngưỡng. Ghi lại để amendment sau xem xét T3 với ngưỡng hoặc chọn cue khác.

## Bước 5: port D5 sang Kotlin (commit 13b2aeb)
- Range mới `range=d5`, gồm các file:
  - `depth/RangeD5.kt`, `LadderD4.kt`, `HybridEkf.kt`, `D5Params.kt`;
  - asset `d5_v13.json` lấy từ bundle (dtt 856e08c, có sha nguồn).
- Parity với Python (`RangeD5GoldenTest`, fixture `make_d5_golden.py`): 584 frame / 2084 object của run A73.
  - D4 khớp trong 1e-9, D5 khớp trong 1e-6.
  - Offset tự hiệu chỉnh và cờ calibrated khớp ở mọi frame.
- Gradle 616 test, 0 fail. Default không đổi.

## Bước 5b: phone, 16 clip KITTI, range d5 / ttc ekf_h, cặp với baseline bước 2b (`kitti_phone_d5.json`)
| range | AbsRel | Car | Ped | Truck | Van | Cyclist | TTC MAE | FCW P | FCW R | cảnh báo sai/phút |
|---|---|---|---|---|---|---|---|---|---|---|
| v2m (app) | 0.0905 | 0.078 | 0.070 | 0.146 | 0.198 | 0.254 | 0.628 | 0.438 | 0.709 | 2.69 |
| d5 | 0.0869 | 0.072 | 0.084 | 0.136 | 0.189 | 0.225 | 0.629 | 0.412 | 0.700 | 2.92 |

Áp gate bước 5b:
- CI95 ΔAbsRel [−0.0104; +0.0032]: cận trên không < 0, **trượt**.
- FCW recall 0.700 ≥ 0.689: đạt.
- Cảnh báo sai 2.92 > 2.69: **trượt**.

**D5 NOT PASS trên phone.** Trượt 2 gate nên luật 12c không áp dụng. Giữ `v2m`, không chạy ABBA A73 (bước 6).

Ghi chú:
- Trên PC (21 chuỗi, detector D1), D5 hơn v2m với CI hoàn toàn < 0. Trên phone (16 chuỗi, detector D-d) thì ước lượng điểm vẫn tốt hơn (−0.0036), nhưng CI cắt 0.
- Pedestrian xấu đi trên phone: 0.070 → 0.084.
- App truyền cho DepthTtcStage cả box mà tracker dự đoán, còn Python replay chỉ dùng box detect thật. Đây có thể là một nguồn khác biệt. Ghi lại cho amendment sau, chưa kiểm.

## Kết luận amendment 14
- **Không đổi app.** Range giữ `v2m`, TTC giữ `ekf_h`.
- Code D5 (`range=d5`) và các script replay / scorer giữ lại, dùng cho amendment sau.
- Hướng có triển vọng nhất từ số liệu là **T3 (KLT)** cho TTC:
  - trên PC KITTI, MAE giảm 0.645 → 0.595 s, FCW P/R tăng, cảnh báo sai giảm 1.35 → 1.13 / phút;
  - nhưng T3 trượt 1 cảnh real sát ngưỡng trên A73.
  - Nên thử T3 kèm luật cảnh báo kết hợp, ví dụ cảnh báo khi TTC của T3 hoặc của v2m ≤ 2.7 s. Việc này cần một amendment mới được đăng ký trước khi chạy, và phải port KLT sang Kotlin.

## Kiểm thêm (2026-11-22): app có đưa box dự đoán vào D5 không?
- Lấy các run phone `D14d5_`, cho box đã log đi qua Python `OnlineDepth` mode math, dùng intrinsics theo từng chuỗi trong manifest, rồi so với `range_m` phone đã log.
- Kết quả: **16/16 chuỗi khớp 100 % các hàng trong 1e-5 tương đối.**
- Trên KITTI không có hàng `predicted` nào, vì replay every_frame và detector chạy mọi frame.
- Như vậy giả thuyết box dự đoán là **sai**. Port Kotlin khớp Python trên chính box của phone.
- Khoảng cách giữa kết quả PC và phone đến từ detector (D1 trên PC, D-d trên phone) và từ tập chuỗi khác nhau (21 so với 16), không đến từ cách app cấp box cho D5.
