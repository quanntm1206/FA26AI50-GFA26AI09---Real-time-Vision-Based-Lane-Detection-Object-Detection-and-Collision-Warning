# Bàn giao cho Khang — pipeline ADAS hoàn chỉnh (Object + Lane đã xong, Khang ráp Depth + Fusion + Cảnh báo)

Ngày: 2026-10-07 · Người gửi: Quân · Code tại commit `599da8e` (+ commit tài liệu bàn giao) · Nhánh GitHub: `khang/pipeline-handoff-20261007`

## 0. Tóm tắt 30 giây
- Phần **Object** (YOLOv10s + ByteTrack + loại thân xe) và **Lane** (CLRNet-R18, dự phòng UFLD-R18) **chạy được ngay**, offline hoặc
  **song song real-time** cùng Depth Anything V2, xuất JSONL theo contract, đã kiểm trên dữ liệu thật.
- Có sẵn: chuyển lane từ pixel sang **mặt đường (mét)** theo thông số camera, **profile camera KITTI** (21 sequence, từ calib chính thức),
  **chỗ cắm fusion** (`--fusion-hook`) để code của Khang chạy trong cùng vòng lặp real-time.
- **Việc của Khang:** viết hàm fusion (depth trong box → khoảng cách → lọc theo track → TTC → quan hệ làn → mức cảnh báo), điền size prior
  có nguồn, chạy gate role `khang`. Các hàm nền đã có trong `src/adas_baselines` (bảng ở mục 5).

## 1. Gửi những gì, lấy ở đâu
| Thứ | Ở đâu | Dùng để |
|---|---|---|
| Code + tài liệu (nhánh) | GitHub https://github.com/quanntm1206/FA26AI71-vision-adas/tree/khang/pipeline-handoff-20261007 | `git clone` / `git pull` — làm việc, commit trên nhánh này hoặc nhánh con |
| Gói đầy đủ (zip, có weights) | Drive thư mục `ADAS/upload_packages/` (https://drive.google.com/drive/folders/1UMRSfzoa-7mS-3X3iKktB2kmHQdeJwMB) · GitHub Release https://github.com/quanntm1206/FA26AI71-vision-adas/releases/tag/khang-pipeline-20261007 | giải nén là chạy được, không cần git |
| `.sha256.json` đi kèm zip | cùng chỗ | kiểm file tải về không hỏng |

### Trong zip `07_KHANG_PIPELINE_HANDOFF.zip`
| Đường dẫn | Nội dung |
|---|---|
| `README.md`, `AGENTS.md` | file này + hướng dẫn cho agent (Cursor/Claude/Codex) trên máy Khang |
| `repo/` | toàn bộ repo tại commit trên (= nhánh GitHub) |
| `models/yolov10s_best.pt` + `result_yolov10s_seed17.json` | detector BDD100K 10 class (mAP50-95 0.297 val BDD) |
| `models/yolo11s-cls-{car,truck}_best.pt` + result JSON | classifier loại thân xe (top-1 val 0.910 / 0.947) |
| `models/lane_onnx/clrnet-r18.onnx`, `ufld-r18.onnx` | lane ONNX (CULane F1 0.806 / dự phòng), sha256 khớp `quan_provides/lane_roles.json` |
| `camera_profiles/kitti_tracking/0000.json … 0020.json` | profile camera KITTI Tracking (fx, fy, cx, cy từ P2; cao 1.65 m) |
| `samples/kitti_0000/offline/` | output thật `perception_runtime.py` trên KITTI 0000 (track/lane JSONL + manifest) |
| `samples/kitti_0000/parallel/` | output thật `parallel_perception.py` (track/lane/lane_ground JSONL + report) |
| `reports/` | gate máy 1 (`OVERALL READY`), silver eval loại xe, kiểm lane CULane |

Không có ảnh/video dataset trong gói (license BDD100K/KITTI/CULane): Khang tự lấy KITTI/BDD từ Drive `ADAS` (xem `DATA_LOCATIONS.md`).

## 2. Trạng thái từng phần
| Phần | Trạng thái | Bằng chứng |
|---|---|---|
| Detector yolov10s | ✅ xong | gate máy 1 `OVERALL READY {'PASS': 5}` |
| Detector yolo11s / yolov8s + bản `-seg` (có mask) | ⏳ đang train (máy Quân) | sẽ gửi bổ sung, cùng contract → chỉ đổi `--det-result` |
| Tracking ByteTrack | ✅ (config Ultralytics đóng băng, sha trong manifest) | KITTI 0000: offline = song song 154/154 frame |
| Loại thân xe | ✅ | car silver 0.853 ở 89 % box giữ lại; null = không chắc |
| Lane CLRNet/UFLD | ✅ trên CULane | 1000 ảnh CULane: số lane khớp decoder chính thức 100 %, lệch TB 0.017 px |
| Lane → mặt đường | ✅ | KITTI 0000: làn hợp lệ rộng ~3 m; frame không đủ 2 biên → fail-closed có reason |
| Chạy song song real-time + hook | ✅ | `parallel_perception.py`, report schema `object-rv2-parallel-v3` |
| Depth runtime | ✅ có trong runner (Depth Anything V2 Metric Outdoor Small) | Khang đánh giá/đổi model nếu cần |
| **Fusion → TTC → cảnh báo** | ❌ **việc của Khang** | gate `--role khang` (DEP-01, FUS-01..03) |
| Latency chính thức | ⏳ đo trên RTX 4060 laptop (RT-01, INT-01) | số đo máy khác = PROVISIONAL |

## 3. Cài đặt (một lần)
Windows: `repo\Phân chia\Integration_Triet_Khang\machine\run_machine.ps1 -SetupOnly -Author Khang`
Linux/WSL: `bash "repo/Phân chia/Integration_Triet_Khang/machine/run_machine.sh" --setup-only --author Khang`
→ venv Python 3.11 + đúng version package; phải thấy `ENV PASS`. Sau đó `<venv python> -m pip install -e repo --no-deps`
(để `import adas_baselines` dùng được trong code fusion).

## 4. Chạy
```
R=repo/Phân chia/Integration_Triet_Khang ; M=models
# a) offline, xem kết quả + overlay
python "$R/runtime/perception_runtime.py" --images <KITTI>/training/image_02/0000 --out-dir out_offline \
  --det-result $M/result_yolov10s_seed17.json --vt-car-result $M/result_yolo11s-cls-car_seed17.json \
  --vt-truck-result $M/result_yolo11s-cls-truck_seed17.json --lane-roles "$R/quan_provides/lane_roles.json" \
  --onnx-dir $M/lane_onnx --overlay
# b) song song real-time + fusion của Khang
python "$R/runtime/parallel_perception.py" --images <KITTI>/training/image_02/0000 --out-dir out_par \
  --det-result ... --vt-car-result ... --vt-truck-result ... --lane-roles ... --onnx-dir $M/lane_onnx \
  --camera camera_profiles/kitti_tracking/0000.json --every depth=3 --source-fps 0 --fusion-hook <module>:hook
```
`--source-fps 0` = xử lý mọi frame càng nhanh càng tốt (hàng đợi dồn → nhiều frame bị đánh STALE: KITTI 0000 đo được 96/154 frame degraded, e2e p50 268 ms).
**Đánh giá đúng điều kiện real-time trên KITTI: `--source-fps 10`** (nhịp thật của KITTI) — đo trên máy Quân (RTX 5060 Ti, đang train song song → PROVISIONAL):
128/154 frame được xử lý, 26 bị bỏ, e2e p50 77 ms / p95 213 ms, 12 frame degraded. `--source-fps 10` (KITTI) / `30` (camera) = mô phỏng camera thật: frame đến
khi còn bận sẽ bị **bỏ** (đúng hành vi an toàn: dữ liệu cũ không được dùng để cảnh báo). Video: `--video file.mp4` thay `--images`.
Chi tiết tham số/output: `repo/Phân chia/Integration_Triet_Khang/runtime/README.md`.

## 5. Khang làm tiếp (thứ tự đề xuất)
| Bước | Việc | Dùng hàm có sẵn | Kiểm |
|---|---|---|---|
| 1 | Hàm `hook(frame, track_row, lane_row, lane_ground, depth, ages_ms)` (mẫu: `runtime/example_fusion_hook.py`) | — | chạy (b) không có `FUSION_HOOK_ERROR` |
| 2 | Khoảng cách từ depth trong box/vùng lõi box (scale box từ ảnh gốc sang kích thước depth map!) | `adas_baselines.depth.metrics.object_distance_median` | |
| 3 | Cue kích thước (size prior có nguồn, `vehicle_type` nếu có) + cue điểm chạm mặt đường (`lane_ground.detection_ground_contact`) | `depth.geometric.estimate_size_range`, `estimate_ground_contact_range` | FUS-01 |
| 4 | Trộn cue + lọc theo track (một filter mỗi `track_id`) | `fuse_range_cues`, `GeometricRangeFilter` | |
| 5 | TTC + quan hệ làn + mức cảnh báo | `depth.ttc.estimate_ttc`, `lane.relation.classify_track_lane_relation`, `depth.ttc.classify_warning` | |
| 6 | Ghi `track_range_risk_v1` (hook trả về list row) | contract `contracts/track_range_risk_v1.schema.json` | FUS-02 |
| 7 | Đánh giá khoảng cách: KITTI Tracking `label_02` có vị trí 3D (cột location x,y,z, toạ độ camera) → GT khoảng cách để tự kiểm; bản nộp FUS-03 theo `contracts/distance_eval_v1.schema.json` | | FUS-03 |
| 8 | Nộp: `gates/gate_handoff.py --role khang` → dán dòng `OVERALL` | | READY |
Chi tiết REQ: `REQUIREMENTS.md`; giao diện hàm: `interfaces/INTERFACES.md`; size prior / vehicle_type: `KHANG_DEPTH_INTEGRATION.md`.

## 6. Giới hạn đã đo (đọc trước khi tin vào cảnh báo)
- Lane chỉ được kiểm trên CULane. Trên KITTI 0000 CLRNet báo cả **lane ego giả** trên đường không kẻ vạch → khi chưa tự kiểm trên video của nhóm,
  không phát cảnh báo dựa vào quan hệ làn; thiếu lane/không hợp lệ → `in_ego_path` = UNKNOWN → fail-closed.
- **BDD100K không có calib camera theo từng video** → không có lane trên mặt đường / cue điểm chạm cho BDD trừ khi tự calibrate; chỉ dùng depth + size.
  KITTI có calib chính thức (profile trong gói). Khoảng cách tính **từ camera** (offset tới tâm xe = 0).
- `vehicle_type = null` = không chắc (box < 48 px hoặc conf thấp) → dùng prior theo class.
- Số FPS/latency đo trên máy Quân khi GPU đang train job khác → không phải kết quả latency.

## 7. Liên hệ / quy tắc
Không sửa `protocol/*.json`, `contracts/*`, file đóng băng (cần đổi → báo Quân). Lỗi/thiếu trường ở output Object/Lane: gửi Quân kèm `run_manifest.json`.
