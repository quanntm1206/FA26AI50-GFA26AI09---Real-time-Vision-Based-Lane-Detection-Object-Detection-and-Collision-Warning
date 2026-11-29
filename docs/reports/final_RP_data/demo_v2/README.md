# Demo prototype v2: cảnh báo 2 tầng có âm thanh (A73, 2026-11-26)

**File quay:** `rec2_v2sound_Screen_Recording_20261126_123219.mp4` (Samsung Screen recorder, âm thanh media). Clip nguồn `clip.mp4` = `LaneTeach_20261004_082052.mp4` từ giây 0, dài 120 s,
phát lại theo thời gian thực trong app AdasTest (build đo của amendment 74, lane trên HTP) với `demo=1`.

- **Stack:** mặc định của app (D-d, lane student, v2m, ekf_h, on40, geo_hold, S12), luật cảnh báo không đổi.
- **Âm** (protocol `prototype_v2_alerts` + addendum_b):
  - Tiếng "ting" khi bắt đầu CHÚ Ý (TTC ≤ 2.7 s), tối đa 1 lần / 3 s.
  - Chuỗi bíp ~0.7 s khi KHẨN (TTC ≤ 1.5 s) giữ ≥ 0.5 s và xe > 15 km/h, tối đa 1 lần / 3 s. Còn lại chỉ nháy đỏ.
- Phát qua luồng media (`alert_stream=media`) để trình quay màn hình thu được; app thật dùng luồng ALARM.

**Lưu ý:**
- Đây là **demo đã chọn lọc**: cửa sổ được `scripts/phone/pick_demo_windows.py` chọn theo nhãn bro đã gán (`picks.csv`). Không phải số liệu đo.
- Phát lại theo thời gian thực nên mỗi lần chạy có thể lệch vài cảnh báo.
- FPS khi quay màn hình thấp hơn lượt đo 74 (xem `run/metrics.csv`).
- Mức khẩn chưa đạt gate amendment 64.
- Bản quay trước (`../rec1_v1sound_*.mp4`) dùng âm cũ: 3 chuỗi bíp, chữ "PHANH!". Sau khi owner thấy quá gắt thì đổi sang âm hiện tại.

## Các cảnh báo trong lượt quay
Cột thời gian là thời gian trong clip (s). Mốc 0 của bản quay màn hình sớm hơn vài giây vì có thời gian khởi động app.
Nhãn là nhãn owner gán trên lượt chạy gốc của amendment 74, khớp trong ±1.5 s.

| t clip (s) | cảnh báo | TTC (s) | nhãn owner |
|---|---|---|---|
|    6.3 | KHẨN hiện (đỏ) | 1.2 | V+Y (đúng, có nguy hiểm) |
|    6.9 | KHẨN hiện (đỏ) | 1.0 | V+Y (đúng, có nguy hiểm) |
|    7.3 | CHÚ Ý (vàng) | 2.1 | V+Y (đúng, có nguy hiểm) |
|    9.9 | CHÚ Ý (vàng) | 2.4 | V+Y (đúng, có nguy hiểm) |
|   11.7 | CHÚ Ý (vàng) | 1.7 | V+Y (đúng, có nguy hiểm) |
|   12.9 | KHẨN hiện (đỏ) | 1.0 | V+Y (đúng, có nguy hiểm) |
|   13.4 | CHÚ Ý (vàng) | 2.2 | V+Y (đúng, có nguy hiểm) |
|   14.8 | KHẨN hiện (đỏ) | 1.0 | V+Y (đúng, có nguy hiểm) |
|   22.9 | CHÚ Ý (vàng) | 2.3 | V+Y (đúng, có nguy hiểm) |
|   23.8 | CHÚ Ý (vàng) | 2.1 | V+Y (đúng, có nguy hiểm) |
|   24.3 | KHẨN hiện (đỏ) | 1.4 | V+Y (đúng, có nguy hiểm) |
|   27.8 | KHẨN hiện (đỏ) | 1.1 | chưa gán |
|   47.4 | CHÚ Ý (vàng) | 1.5 | V+Y (đúng, có nguy hiểm) |
|   47.5 | KHẨN hiện (đỏ) | 1.0 | V+Y (đúng, có nguy hiểm) |
|   48.4 | CHÚ Ý (vàng) | 2.2 | V+Y (đúng, có nguy hiểm) |
|   48.5 | KHẨN hiện (đỏ) | 1.0 | V+Y (đúng, có nguy hiểm) |
|   49.3 | CHÚ Ý (vàng) | 2.7 | V+Y (đúng, có nguy hiểm) |
|   49.4 | KHẨN hiện (đỏ) | 1.3 | chưa gán |
|   50.5 | KHẨN hiện (đỏ) | 0.7 | chưa gán |
|   51.5 | CHÚ Ý (vàng) | 3.4 | chưa gán |
|   52.1 | CHÚ Ý (vàng) | 2.1 | chưa gán |
|   52.2 | KHẨN hiện (đỏ) | 1.2 | chưa gán |
|   63.9 | CHÚ Ý (vàng) | 2.7 | V+Y (đúng, có nguy hiểm) |
|   64.8 | KHẨN hiện (đỏ) | 1.4 | V+Y (đúng, có nguy hiểm) |
|   66.0 | CHÚ Ý (vàng) | 2.3 | V+Y (đúng, có nguy hiểm) |
|   68.5 | CHÚ Ý (vàng) | 2.2 | V+Y (đúng, có nguy hiểm) |
|   69.4 | KHẨN hiện (đỏ) | 1.5 | V+Y (đúng, có nguy hiểm) |
|   69.7 | KHẨN hiện (đỏ) | 1.2 | V+Y (đúng, có nguy hiểm) |
|   73.4 | CHÚ Ý (vàng) | 2.6 | V+Y (đúng, có nguy hiểm) |
|   74.5 | KHẨN hiện (đỏ) | 1.4 | chưa gán |
|   75.0 | KHẨN kêu | 0.6 | chưa gán |
|   77.1 | CHÚ Ý (vàng) | 2.7 | V+Y (đúng, có nguy hiểm) |
|   78.6 | KHẨN hiện (đỏ) | 1.2 | V+Y (đúng, có nguy hiểm) |
|   79.1 | KHẨN kêu | 0.8 | V+Y (đúng, có nguy hiểm) |
|   79.6 | KHẨN hiện (đỏ) | 1.2 | V+Y (đúng, có nguy hiểm) |
|   83.9 | CHÚ Ý (vàng) | 1.5 | I (báo sai) |
|   84.3 | KHẨN hiện (đỏ) | 1.0 | I (báo sai) |
|   84.8 | KHẨN kêu | 1.0 | I (báo sai) |
|   85.6 | KHẨN hiện (đỏ) | 0.5 | I (báo sai) |
|  116.4 | CHÚ Ý (vàng) | 2.4 | chưa gán |
|  118.0 | CHÚ Ý (vàng) | 2.3 | chưa gán |

## File
- `clip.mp4`, `gps.csv`: đầu vào (GPS dịch mốc theo clip, có lat/lon cho S12).
- `run/`: log của lượt quay (`events.csv` có các dòng `alert_*`, `tracks.csv`, `metrics.csv`, `headless.json`).

headless.json: `{   "video": "demo1_20261004_082052_0000.mp4",   "duration_s": 3600,   "det_model": "yolo11n_tflite_544x960",   "alerts": "on",   "demo": true,   "det_variant": "544x960_fp16_dd",   "det_backend": "gpu",   "gpu_opts": "tuned",   "thermal_policy": "app_v9",   "lane": "on",   "gps_csv": "demo1_20261004_082052_0000_gps.csv",   "lane_mode": "async",   "lane_model": "ufldv2s800_a13d2_htp",   "lane_thre...`
