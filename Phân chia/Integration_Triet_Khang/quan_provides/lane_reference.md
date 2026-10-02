# Lane (Quân) cho tích hợp

- Model chính: **CLRNet-R18 ONNX** (role `desktop_accuracy`, `frozen`). Fallback: **UFLD-R18 ONNX** (role `fallback`, `frozen`). Đường dẫn, sha256, input, preprocess, decoder: `lane_roles.json` (sinh từ `deployment_manifest.json` sha `2fbea384…5c58`).
- LaneATT (`android_balanced`) đang `pending_device_timing` (chờ đo A73) → không dùng làm mặc định.
- Fail-closed (theo manifest): không xuất lane metric khi chưa hợp lệ hash model, session, calibration và độ mới của output → khi đó `classify_track_lane_relation` trả `UNKNOWN` và fusion phải coi `in_ego_path = null`.
- Kiểm ONNX Runtime đang chạy CUDA thật: `session.get_providers()[0] == "CUDAExecutionProvider"` (INT-01 kiểm từ `backend_info.<lane>.onnx_providers_active`).

## Từ output lane tới biên làn trên mặt đường
1. Decode lane theo đúng code đã đóng băng: `scripts/export_quan_lane_onnx.py` (`_load_clrnet` + `sample_clrnet_culane_lane`, hoặc `_load_ufld`), toạ độ pixel ảnh gốc 1640×590 của CULane → **scale** về kích thước ảnh camera thật.
2. Chọn biên trái/phải của làn ego (lane gần nhất mỗi bên tâm ảnh ở đáy ảnh).
3. Chiếu xuống mặt đường: `project_image_points_to_ground(points_px, CameraProfile)` — `src/adas_baselines/lane/intrusion.py:131`; `CameraProfile` (`intrusion.py:27`) cần fx, fy, cx, cy, chiều cao camera, pitch/yaw/roll, offset — **phải từ hiệu chuẩn thật của camera**, không dùng số CARLA cho video thật.
4. Đưa vào `classify_track_lane_relation(left_boundary_ground_points_m=..., right_boundary_ground_points_m=...)` (trái có y > phải; x tiến, y trái).

## Giới hạn phải ghi trong báo cáo tích hợp
- Lane được đánh giá trên CULane (F1 ONNX: CLRNet 0.806, UFLD 0.740 — validation); không có số đo Lane trên video của nhóm.
- Bộ dự đoán "bánh xe đè vạch" trên CARLA: **NO-GO** (Know 112, 115) — không dùng cho cảnh báo.
- Runtime lane trong manifest đo trên RTX 5060 Ti; số cuối phải đo lại trong INT-01 trên RTX 4060 laptop.
