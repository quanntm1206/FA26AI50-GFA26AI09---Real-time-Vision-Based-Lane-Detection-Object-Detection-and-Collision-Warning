# Interface: ai gọi gì, tái dùng code nào

Nguyên tắc: **prediction chuẩn hoá (JSONL theo `contracts/`) mới là interface**, checkpoint không phải. Mọi đường dẫn dưới đây tính từ gốc repo.

## Luồng dữ liệu
```text
camera frame (timestamp_ns, monotonic) ──┬─► Lane (Quân, ONNX)          ─► lane boundaries (ground plane, m) ─────────────┐
                                          ├─► Object + ByteTrack (Triết) ─► track_frame_v1 ──────────────────────────────┤
                                          └─► Depth (Khang, mỗi 3 frame)  ─► depth_frame_v1 ──────────────────────────────┤
                                                                                                                          ▼
                                       Fusion (Khang) theo frame_id/timestamp_ns ─► track_range_risk_v1 (mỗi track, mỗi frame)
```

## Triết — phải cung cấp
1. **Adapter có sẵn để mở rộng** (không viết lại): `UltralyticsByteTrackAdapter` — `src/adas_baselines/detection/external.py:139` (dùng `model.track(tracker="bytetrack.yaml", persist=True)`). Phần còn thiếu phải bổ sung trong code mới của Triết (không sửa file baseline/fairness, xem `Phân chia/README.md`):
   - đo `timing_ms` (pre/infer/post/tracking) — adapter hiện để toàn 0 (OUT-01 bắt lỗi này);
   - bbox theo **pixel ảnh gốc** (Ultralytics `boxes.xyxy` đã ở ảnh gốc — giữ nguyên, không dùng toạ độ letterbox 640);
   - `broad_class` theo `contracts/class_mapping_v1.json` (BDD `pedestrian`/`rider` → `person`);
   - `contact_point_px` = ((x1+x2)/2, y2); `truncated` = box chạm viền (≤ 2 px);
   - model `-seg`: `masks.xy` (polygon pixel ảnh gốc) → `mask` `polygon_px`; model detect: `mask: null`, `mask_source: "none"`;
   - kiểm thứ tự kênh: Ultralytics nhận BGR khi đưa numpy (runner hiện đổi RGB→BGR ở `object_rv2/parallel_pipeline/parallel_runner.py:96`).
2. **Fairness config mới** cho v11/v8: `src/adas_baselines/detection/config.py` chỉ cho YOLOv10 n/s/m → tạo config/experiment mới, **giữ** baseline cũ, ghi lý do.
3. **Seg training**: `object_rv2/common/train_one.py` hiện ghi `metrics.box` → bản seg phải ghi thêm `metrics.seg` theo `contracts/seg_result_v1.schema.json`.
4. **Object backend trong runner song song**: `parallel_runner.py:96-113` hiện chỉ trả `{"boxes": n}` → phải trả bản ghi `track_frame_v1` và ghi `parallel/track_frames.jsonl` (INT-02).

## Khang — phải cung cấp (fusion dùng hàm có sẵn)
| Bước | Hàm có sẵn | Ghi chú |
|---|---|---|
| depth trong mask/box | `object_distance_median(depth_map, bbox_xyxy)` — `src/adas_baselines/depth/metrics.py:66` | Thêm biến thể theo mask và vùng lõi box (ví dụ 50 % giữa–dưới). **Phải scale box/mask** từ ảnh gốc sang độ phân giải depth map — hàm hiện không tự scale |
| range theo kích thước | `estimate_size_range(...)` — `depth/geometric.py:81` | L/W/H/sigma từ `fusion/size_prior_v1.json`; `truncated=true` → không dùng cue này |
| range theo điểm chạm | `estimate_ground_contact_range(contact_point_px, camera_profile, ...)` — `depth/geometric.py:131` | `CameraProfile` — `src/adas_baselines/lane/intrusion.py:27` (fx, fy, cx, cy, chiều cao, pitch/yaw/roll camera) |
| trộn cue | `fuse_range_cues(track_id, cues, timestamp_ns, max_age_ns=300_000_000, disagreement_sigma=3.0)` — `depth/geometric.py:180` | abstain có sẵn: `CUE_DISAGREEMENT_3SIGMA`, `NO_VALID_RANGE_CUE`, `STALE_CUE_IGNORED` |
| lọc theo thời gian | `GeometricRangeFilter.update(...)` — `depth/geometric.py:282` | **Một instance cho mỗi track_id**; reset khi track mất / đổi ID |
| TTC | `estimate_ttc(observations, method=...)` — `depth/ttc.py:43` | lịch sử `(timestamp_seconds, distance_m)` tăng nghiêm ngặt, ≥ 2 điểm; null + `not_closing` khi không tiến lại gần |
| quan hệ làn | `classify_track_lane_relation(track=TrackFootprint(...), left/right_boundary_ground_points_m, ...)` — `src/adas_baselines/lane/relation.py:110`; gom ứng viên: `select_lane_risk_candidates` — `lane/risk_gate.py:47` | biên làn từ Quân (ground plane, trái y > phải y); quá 300 ms → `UNKNOWN` |
| mức cảnh báo | `classify_warning(distance_m, ttc_seconds, in_ego_path: bool, ...)` — `depth/ttc.py:126` | `in_ego_path` null (UNKNOWN) → coi như không trong làn → `safe` (fail-closed) |

Tham khảo cách dựng `TrackFootprint` hiện có: `scripts/run_quan_step_c_replay.py:103`.
Contract chính thức: `contracts.py` (v1, một `RiskAssessment` mỗi frame) và `contracts_v2.py` (`GeometricRangeEstimate`, `TrackLaneRelation`). Chưa có object risk theo track trong contract dùng chung → dùng `contracts/track_range_risk_v1.schema.json` của gói này; muốn đưa vào `contracts_v2.py` thì Quân mở đề xuất.

## Quân — cung cấp
- Lane ONNX + hash: `quan_provides/lane_roles.json`, hướng dẫn: `quan_provides/lane_reference.md`.
- Gate + contract trong gói này; review đề xuất đổi contract dùng chung.
