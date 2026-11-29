# Cấu trúc thư mục nộp

Mỗi lần nộp là một thư mục mới (không ghi đè lần trước), tên = `run_id`. Mẫu đầy đủ (dữ liệu giả, chỉ minh hoạ format): `gates/fixtures/example_pass/`.
Tạo lại mẫu: `python gates/make_fixtures.py --out <thư mục mới>`.

```text
<run_id>/
  manifest.json                 # contracts/submission_manifest_v1.schema.json — liệt kê MỌI file + sha256
  env/gate_env.json             # output của gates/gate_env.py, chạy trên đúng máy/môi trường sinh kết quả
  ... (theo role, bên dưới)
```

## Triết (`--role triet`)
```text
detection/result_yolov10s_seed17.json     # object_rv2/common/train_one.py (object-rv2-result-v1)
detection/result_yolo11s_seed17.json
detection/result_yolov8s_seed17.json
segmentation/result_yolo11s-seg_seed17.json   # contracts/seg_result_v1.schema.json
segmentation/result_yolov8s-seg_seed17.json
tracking/bytetrack.yaml                   # copy nguyên file tracker dùng thật
tracking/tracking_metrics.json            # contracts/tracking_metrics_v1.schema.json
tracks/<model_id>/track_frames.jsonl      # contracts/track_frame_v1.schema.json; ≥1 model detect + ≥1 model segment
latency/latency.json                      # benchmark_latency.py, 1 lần chạy cho cả 5 checkpoint
```
Checkpoint `best.pt` (lớn) không nằm trong thư mục nộp: ghi vào `manifest.json → external_files` (`path`, `sha256`) và `best_pt` trong result.

## Từng máy (`--role machine_1_light | machine_2_medium | machine_3_heavy`)
Do `machine/run_machine.*` tự tạo (`machine/submission_tools.py make`). Chỉ chứa model được giao cho máy đó:
```text
handoff_<máy>_<thời gian>/
  manifest.json  env/gate_env.json
  detection/result_<model>_seed17.json          # model detection của máy
  segmentation/result_<model>-seg_seed17.json   # chỉ máy vừa/mạnh
```
`best.pt` nằm ngoài, ghi trong `manifest.json → external_files`. Kết quả smoke không bao giờ được đóng gói.
Riêng máy mạnh (khi chạy với `-Kitti`): thêm `tracking/tracking_metrics.json`, `tracking/bytetrack.yaml`, `tracks/yolov8s/track_frames.jsonl`, `tracks/yolov8s-seg/track_frames.jsonl` (KITTI chuỗi 0000) → TRK-01, OUT-01..03.

## Khang (`--role khang`)
```text
depth/depth_frames.jsonl                  # contracts/depth_frame_v1.schema.json
depth/<maps...>                           # depth map đã tham chiếu (hoặc external_files nếu quá lớn)
fusion/size_prior_v1.json                 # từ contracts/size_prior_v1.template.json, status "filled"
fusion/track_range_risk.jsonl             # contracts/track_range_risk_v1.schema.json
fusion/distance_eval.json                 # contracts/distance_eval_v1.schema.json (CARLA GT, ablation mask vs box)
```

## Tích hợp (`--role integration`) — chạy trên RTX 4060 laptop để có PASS
```text
parallel/parallel_D.json                  # report parallel_runner.py, cấu hình D
parallel/track_frames.jsonl               # object backend xuất track_frame_v1 trong CÙNG lần chạy
parallel/track_range_risk.jsonl           # fusion của Khang trong CÙNG lần chạy
```

## Tạo manifest
```python
import hashlib, json, pathlib
root = pathlib.Path("<run_id>")
files = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
         for p in sorted(root.rglob("*")) if p.is_file() and p.name != "manifest.json"}
json.dump({"schema": "handoff-submission-v1", "role": "triet", "run_id": root.name, "created_utc": "<ISO UTC>",
           "author": "<tên>", "git_revision": "<git rev-parse HEAD>", "files": files,
           "external_files": {"yolo11s-seg best.pt": {"path": "<đường dẫn>", "sha256": "<sha>"}}},
          open(root / "manifest.json", "w", encoding="utf-8"), indent=1)
```
