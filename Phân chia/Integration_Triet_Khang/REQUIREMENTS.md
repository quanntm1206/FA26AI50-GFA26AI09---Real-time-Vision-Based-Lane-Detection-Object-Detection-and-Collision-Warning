# REQUIREMENTS — Gói tích hợp Triết + Khang (v1, 2026-10-02)

Mọi requirement dưới đây được kiểm bằng máy: `python gates/gate_handoff.py --role <triet|khang|integration> --submission <thư mục nộp>`.
Trạng thái mỗi REQ: **PASS** · **FAIL** (có nhưng sai) · **PENDING** (chưa có bằng chứng) · **PROVISIONAL** (đạt ngưỡng nhưng đo ngoài RTX 4060 laptop).
Kết luận: `READY` chỉ khi mọi REQ của role là PASS (exit 0); có FAIL → `NOT_READY` (exit 2); còn lại → `INCOMPLETE` (exit 3).

## Quyết định đã chốt (người dùng, 2026-10-02)
- Detection: **yolov10s, yolo11s, yolov8s** (chỉ scale s), cùng trainer `ultralytics==8.4.171`, cùng protocol.
- Mask **bắt buộc**: **yolo11s-seg, yolov8s-seg** train trên BDD100K ins_seg. YOLOv10 không có bản `-seg` chính thức ([docs](https://docs.ultralytics.com/models/yolov10/)) → v10s đi vào tích hợp bằng depth vùng lõi box và phải ghi rõ là fallback.
- **Khang viết fusion**; Triết cấp track theo contract; Quân cấp lane + gate.

## Bảng requirement

| REQ | Owner | Yêu cầu (đo được) | Bằng chứng trong bài nộp |
|---|---|---|---|
| ART-01 | cả ba | `manifest.json` đúng `contracts/submission_manifest_v1.schema.json`; role khớp; **mọi** file (trừ manifest) được liệt kê với sha256 đúng; file ngoài (checkpoint) ghi path + sha256 | `manifest.json` |
| ENV-01 | cả ba | Chạy `gates/gate_env.py` trong đúng môi trường: Python 3.11; torch `+cu128` và CUDA khả dụng; `ultralytics==8.4.171`; ONNX Runtime **thực sự** chạy trên CUDAExecutionProvider (gate chạy 1 session thật); GPU ≥ 8 GB | `env/gate_env.json` |
| DET-01 | Triết | 3 file `result_<model>_seed17.json` (schema `object-rv2-result-v1`, sinh bởi `object_rv2/common/train_one.py`): không phải smoke, `protocol_sha256` là `protocol/train_protocol_v1.json` hoặc protocol object_rv2 kế thừa, ultralytics đúng pin, override chỉ `batch`/`workers`, **`dataset_pack_sha256` = sha của `bdd100k_det_yolo_v2` trong `protocol/dataset_registry_v1.json`** (v1 INVALID: thiếu pedestrian/motorcycle/bicycle; registry còn PENDING → DET-01 PENDING) | `detection/` |
| DET-02 | Triết | mAP50, mAP50-95, P, R trong [0,1]; per-class mAP50-95 đủ **10** class BDD; `best_pt.sha256` có | `detection/` |
| SEG-01 | Triết | 2 file `result_<model>_seed17.json` đúng `contracts/seg_result_v1.schema.json`; `dataset_pack_sha256` = sha pack ins_seg đã đăng ký trong `protocol/dataset_registry_v1.json` (chưa đăng ký → PENDING) | `segmentation/` |
| SEG-02 | Triết | per-class mask mAP50-95 đủ **8** class ins_seg; báo cả box mAP và mask mAP | `segmentation/` |
| VTC-01 | Triết (máy yếu train) | Classifier loại thân xe `yolo11s-cls` (block `vehicle_type` của `protocol/train_protocol_v1.json`) trên pack `vehicle_type_cls_v1` (CompCars + MIO-TCD, val = mẫu xe chưa thấy): `vehicle_type/result_yolo11s-cls_seed17.json` schema `vehicle-type-result-v1`, không smoke, `dataset_pack_sha256` = registry, top-1 + độ chính xác **từng class** + số ảnh val từng class + confusion matrix đầy đủ, `best_pt.sha256`. Không có ngưỡng accuracy cứng; dùng trong fusion qua trường tuỳ chọn `vehicle_type` của `track_frame_v1` và `size_prior_v1.vehicle_types` (FUS-01 kiểm citation) | `vehicle_type/` |
| TRK-01 | Triết | `tracking_metrics.json` đúng schema trên KITTI Tracking; protocol v2 = yolov8s detect + imgsz 960 + BoT-SORT trên report_split + `metrics_kitti_filtered` (legacy ByteTrack vẫn PASS kèm ghi chú superseded) | `tracking/` |
| OUT-01 | Triết | `tracks/<model>/track_frames.jsonl` đúng `contracts/track_frame_v1.schema.json` cho **≥1 model detect và ≥1 model segment**; bbox theo pixel ảnh gốc (đã bỏ letterbox) và nằm trong ảnh; `contact_point_px` = tâm mép dưới box; `truncated` = box chạm viền; class_id/label/broad_class khớp `contracts/class_mapping_v1.json`; timing đo thật (không toàn 0); model detect không xuất mask | `tracks/` |
| OUT-02 | Triết | Tỉ lệ target (broad_class ≠ null) có `track_id` ≥ `track_id_ratio_min`; trung vị độ dài track ≥ `median_track_length_min` frame; timestamp tăng nghiêm ngặt, frame_id không trùng | `tracks/` |
| OUT-03 | Triết | Với model segment: tỉ lệ target có mask ≥ `seg_mask_ratio_min`; điểm polygon nằm trong bbox (± `bbox_tolerance_px`), RLE đúng kích thước ảnh | `tracks/<seg model>/` |
| RT-01 | Triết | `latency.json` của `object_rv2/common/benchmark_latency.py`, **một lần chạy cho cả 5 checkpoint**; total p95 mỗi model ≤ `model_total_p95_ms_max`; chỉ PASS khi GPU tên chứa `final_gpu_substring` | `latency/latency.json` |
| DEP-01 | Khang | `depth/depth_frames.jsonl` đúng `contracts/depth_frame_v1.schema.json`; metric (m), sha của từng depth map, timestamp tăng nghiêm ngặt | `depth/` |
| FUS-01 | Khang | `fusion/size_prior_v1.json` điền từ `contracts/size_prior_v1.template.json`: L/W/H/sigma > 0 cho car, truck, bus, person, bicycle, motorcycle; mỗi class có citation kèm URL; **không** tune trên tập CARLA dùng để đánh giá | `fusion/size_prior_v1.json` |
| FUS-02 | Khang | `fusion/track_range_risk.jsonl` đúng `contracts/track_range_risk_v1.schema.json` + luật fail-closed: cue value/sigma cùng null hoặc cùng có; abstain phải có reason code; depth quá `stale_ms` thì không dùng cue depth; range fused có thì phải có valid_cues + sigma; TTC chỉ khi đang tiến lại gần và lịch sử ≥ 2; `in_ego_path` không phải `true` → level `safe`; relation `UNKNOWN` → `in_ego_path` null; presentation luôn `OFF` ở v1; timestamp từng track tăng nghiêm ngặt | `fusion/` |
| FUS-03 | Khang | `fusion/distance_eval.json` đúng `contracts/distance_eval_v1.schema.json`: đo trên CARLA (GT hình học actor), **ablation bắt buộc** mask_median / box_core_median / box_full_median / fused (MAE, AbsRel, p90, coverage, n); `size_prior_sha256` khớp file prior; `tuned_on_this_set: false` | `fusion/distance_eval.json` |
| (máy) | từng máy | Role `machine_1_light` / `machine_2_medium` / `machine_3_heavy`: ART-01, ENV-01 + danh sách `requirements` của máy trong `protocol/machine_assignment_v1.json` (yếu: DET-01/02 · vừa: + SEG-01/02 · mạnh: + SEG-01/02, TRK-01, OUT-01..03), chỉ cho **đúng các model được giao**; bài nộp do `machine/run_machine.*` tự đóng gói | `handoff_<máy>_*/` |
| INT-01 | tích hợp | Report `parallel_runner.py` cấu hình D (`source_fps` = `source_fps`, depth mỗi `depth_every_n` frame, stale `stale_ms`), có đủ lane + object + depth; throughput ≥ `throughput_fps_min`; tỉ lệ drop ≤ `dropped_frame_ratio_max`; e2e p95 ≤ `e2e_p95_ms_max`; peak VRAM ≤ `peak_vram_mb_max`; lane ONNX chạy trên CUDA EP; chỉ PASS trên RTX 4060 laptop | `parallel/parallel_D.json` |
| INT-02 | tích hợp | Cùng lần chạy song song đó xuất `track_frames.jsonl` (từ object backend, không chỉ số box) và `track_range_risk.jsonl`; cả hai qua kiểm OUT-01 / FUS-02; frame_id của fusion phải có trong track_frames | `parallel/` |

## Ngưỡng số (nguồn duy nhất: `gates/common.py::THRESHOLDS`)

| Khoá | Giá trị | Ghi chú |
|---|---|---|
| `model_total_p95_ms_max` | `12.0` | ms, Ultralytics predict 640, batch 1, FP16 (pre + infer + post) |
| `throughput_fps_min` | `29.5` | FPS, camera 30 FPS |
| `dropped_frame_ratio_max` | `0.01` | dropped / offered |
| `e2e_p95_ms_max` | `66.0` | ms từ lúc chụp tới kết quả ghép (2 frame @30 FPS) |
| `peak_vram_mb_max` | `8192.0` | MB, khớp `integration_pipeline_selection_protocol.md` (≤ 8 GB RTX 4060) |
| `depth_every_n` | `3` | cấu hình D |
| `source_fps` | `30.0` | |
| `stale_ms` | `300.0` | khớp `fuse_range_cues` và `classify_track_lane_relation` |
| `bbox_tolerance_px` | `2.0` | |
| `track_id_ratio_min` | `0.95` | |
| `median_track_length_min` | `5` | frame |
| `seg_mask_ratio_min` | `0.9` | |
| `final_gpu_substring` | `4060` | máy đo runtime cuối |

Không có ngưỡng mAP cứng: số accuracy phải có thật, kèm raw evaluator + hash. Chọn model cuối theo `integration_pipeline_selection_protocol.md` (recall sự kiện nguy hiểm, false alarm, p95, VRAM).

## Không được làm
- Dùng BDD100K test hoặc sealed integration test để chọn model; tune size prior/threshold trên tập CARLA dùng cho FUS-03.
- Sửa `src/adas_baselines/contracts.py`, `pipeline.py`, class order, evaluator. Cần đổi thì mở đề xuất cho Quân (migration note + regression test).
- Ghi đè run/result đã xong; auto-download weight trong run được chấm.
- Bật cảnh báo cho xe thật. `presentation` phải là `OFF` ở v1.
