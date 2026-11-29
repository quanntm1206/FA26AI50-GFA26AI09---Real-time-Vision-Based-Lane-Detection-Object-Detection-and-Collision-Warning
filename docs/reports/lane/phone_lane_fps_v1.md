# Lane không còn chặn FPS trên Samsung A73: kết quả v1 (2026-11-04)

Protocol đăng ký trước: [`phone_lane_fps_protocol_v1.json`](phone_lane_fps_protocol_v1.json) (commit `05f6ad2` trước số đầu tiên,
amendment 1–3 ghi trước khi xem số liên quan). Số liệu: [`phone_lane_fps_v1/phone_lane_fps_v1.json`](phone_lane_fps_v1/phone_lane_fps_v1.json),
chart vẽ từ JSON đó bằng `scripts/phone/lane_fps_report.py`. Nhánh `app/exp-lane-phone-fps`.

## TL;DR
- **Tách lane ra thread riêng (async) bỏ được nút thắt nối tiếp**: 2 phút đầu (máy còn mát) FPS pipeline 3.92 → 6.07 (800 fp32),
  → 9.51 (800 int8 + XNNPACK 4 thread) ≈ mức tắt lane (9.6).
- **Nhưng FPS 10 phút bị nhiệt chặn**: mọi cấu hình lên Android SEVERE sau 110–190 s và ở SEVERE 350–440 s / 600 s;
  `ThermalPolicy` dừng suy luận ở SEVERE → FPS 10 phút chỉ 1.6–2.9.
- **Luật chọn đăng ký trước: không biến thể nào đạt đủ G1–G4** → giữ cấu hình app hiện tại (sync, CLRNet 800 fp32). Kết quả âm, ghi lại đầy đủ.
- Nút thắt tiếp theo là **chính sách nhiệt**, không phải lane: đề xuất ở §5 (chưa áp dụng, chờ duyệt).

## 1. Biến thể lane (tĩnh, 300 ảnh CULane VAL trên A73, CPU ORT trừ split)

| Biến thể | infer p50 ms | G1 parity phone/PC (≥0.95) | G2 VAL F1 đường app (≥0.795368) |
|---|---|---|---|
| clrnet800 fp32 (hiện tại) | 423 | 1.000 ✅ | 0.805368 ✅ |
| clrnet800 int8 backbone_neck | 272 | 0.827 ❌ | 0.804093 ✅ |
| clrnet640 fp32 | 346 | 0.997 ✅ | 0.795347 ❌ (thiếu 2e-5) |
| clrnet640 int8 (calib mới) | 251 | 0.750 ❌ | 0.795476 ✅ |
| clrnet640 split GPU (bn TFLite fp16 GPU + head ORT CPU) | 345 | 0.990 ✅ | = 640 fp32 ❌ |

- F1 800 tái lập đúng số đóng băng trước đây (0.805368 / 0.804093) → script đường app đúng.
- **int8 trượt parity**: ORT Android 1.20 cho lane khác ORT 1.26 trên PC (QDQ kernels khác) → F1 PC không đại diện cho điện thoại.
- **Split GPU không nhanh hơn**: cả 97 node backbone+neck chạy GPU (logcat), nhưng head CLRNet (GridSample, ScatterND, nhiều op nhỏ)
  chiếm ~54% thời gian (PC CPU 4 thread: bn 21 ms, head 25 ms) dù ít MAC → chuyển bn lên GPU không giảm tổng.

![Static latency](phone_lane_fps_v1/lane_static_latency.png)

## 2. Stream 10 phút (detector 544x960 fp16 GPU, clip a73_130656, uncapped, nguội trước mỗi lượt: NONE + SKIN ≤ 36 °C)

| Cấu hình | FPS 2 phút đầu | FPS 10 phút | det p50 ms | lane p50 ms | tuổi lane p50/p95 ms | SEVERE s | SEVERE lần đầu |
|---|---|---|---|---|---|---|---|
| sync 800 fp32 (baseline) | 3.92 | 1.61 | 66.9 | 479 | 582 / 729 | 350 | ~190 s |
| async 800 fp32 | 6.07 | 2.08 | 70.2 | 529 | 718 / 1045 | 440 | ~110 s |
| async 800 int8 | 7.14 | 2.23 | 70.1 | 337 | 440 / 649 | 400 | ~130 s |
| async 800 int8, 2 thread | 9.02 | 2.42 | 68.3 | 400 | 547 / 770 | 440 | ~120 s |
| async 800 int8, XNNPACK 4 | 9.51 | 2.92 | 68.1 | 312 | 446 / 648 | 430 | ~140 s |
| async 640 int8 | 7.17 | 2.31 | 69.5 | 311 | 418 / 605 | 400 | ~120 s |
| async 640 split GPU | 6.99 | 2.25 | 70.6 | 421 | 556 / 816 | 410 | ~150 s |

- det_ms async tăng ≤ 5.5% so với sync (G4 phần det đạt), lane async chậm hơn ~10% (tranh CPU).
- **G4 trượt** cho mọi bản async: SEVERE nhiều hơn baseline (máy làm nhiều việc hơn mỗi giây → nóng nhanh hơn).
- **G3 không đánh giá được thực chất**: suy luận dừng phần lớn video → 0–2 lane event mỗi lượt (baseline 2) → match rate 0–0.5.
- FPS trung vị theo phút ≈ 0–0.9 vì nhiều phút không có frame nào (SEVERE).

![FPS by config](phone_lane_fps_v1/fps_by_config.png)
![FPS per minute](phone_lane_fps_v1/fps_per_minute.png)

## 3. Lựa chọn
Theo luật đăng ký trước: cần G1–G4 đạt → **không có ứng viên** (`eligible: []`). App giữ **sync + CLRNet 800 fp32**.
Code async + biến thể lane vẫn có trong app (extra headless `lane_mode/lane_model/lane_threads`), mặc định không đổi hành vi.

## 4. Sai lệch so với kế hoạch (deviation)
1. Calib int8 640 là bộ mới (bộ 500 ảnh gốc đã mất) — amendment 1.
2. Cặp stream đầu (pilot, `runs/stream`) bắt đầu ở trạng thái nhiệt khác nhau → bỏ, siết cool-down — amendment 2.
3. Lượt chính thức = attempt1 của mỗi cấu hình; FPS phút tính trên 600 s yêu cầu — amendment 3. Không chạy lại.
4. Không có unit test JVM cho snapshot async (cần `Bitmap` Android); kiểm bằng stream thật + log `lane_seq/lane_src_t_ns`.
5. Không làm `clrnet800_split_gpu` (điều kiện: 640 split đạt G1–G4 — không đạt).
6. Lỗi vận hành: hàng đợi stream chạy lâu hơn yêu cầu tạm dừng của người dùng ~3 giờ (watcher đọc log bị buffer).

## 5. Đề xuất ThermalPolicy (CHỈ đề xuất, chưa sửa `ThermalPolicy.kt`)
Số đo (`thermal_host.csv`, 7 lượt, 441 mẫu 10 s): NONE ở SKIN ≤ 37.7 °C; LIGHT 38.2–40; MODERATE 39.1–42; **SEVERE 40–42.4 °C**
và SEVERE giữ rất lâu dù SKIN tụt về 40 °C (hysteresis của Android). Đi từ nguội lên MODERATE ~60–90 s, SEVERE ~110–190 s.
1. **SEVERE: giảm thay vì dừng** — chạy detector ở ~2–3 FPS, lane mỗi 5 frame (cảnh báo va chạm không tắt hẳn trong 6–7 phút).
2. **MODERATE: giới hạn theo nhiệt chủ động** — trần FPS = 5 và lane async với khoảng tối thiểu 5 frame, để không chạm SEVERE.
3. **Mát: giữ trần 8** (bỏ trần chỉ làm SEVERE đến sớm hơn; số trên cho thấy FPS cao hơn → SEVERE sớm hơn).
4. Cần đo lại với policy mới (stream 10 phút, cùng cool-down) trước khi đổi code; đo khi máy không cắm sạc như hiện tại.

## 6. Tái lập
- App: `gradlew :app:assembleProtoDebug`; stream: `pwsh scripts/phone/push_bench.ps1 -Stage stream -StreamConfigs 544x960_fp16:gpu -LaneMode async -LaneModel clrnet800_int8 -LaneThreads xnnpack4 -Tag x -Out <dir>`.
- Tĩnh + parity: `push_bench.ps1 -Stage lane -LaneModels clrnet800,...`; `lane_fps_stats.py parity ...`; replica `e5_phone_bench.py replica-lane`.
- F1: `lane_app_path_val.py predict|evaluate|quantize`; split: `clrnet_split.py`, `clrnet_split_check.py`, onnx2tf 1.28.8 (`-osd -coion`).
- Dữ liệu thô: `D:\FA26AI71_lane_phone\` (official, runs_a2, runs, val, int8_640, split640, media). Asset SHA trong `LaneVariants.kt`.
