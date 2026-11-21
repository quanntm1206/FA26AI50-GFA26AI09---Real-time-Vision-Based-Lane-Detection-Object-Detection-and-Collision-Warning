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
