# Output contract v1

`adas_baselines.contracts` là boundary duy nhất giữa lane, detection/tracking, depth và risk. JSON dùng `null` cho giá trị không tồn tại; không dùng `-1`, `inf` hoặc `NaN`.

## Run manifest

Mỗi run bắt buộc ghi:

- Identity: `run_id`, `contract_version`, adapter, source, model name/variant và paper reference.
- Reproducibility: official git revision, seed, config SHA-256, dataset/split và split-manifest SHA-256.
- Input: image width/height và JSON-native preprocessing description.
- Runtime: hardware, environment, dependency snapshot, timezone-aware start/finish timestamps.
- Integrity: relative artifact paths và SHA-256 của từng artifact.

`ExperimentContext` chứa các experiment fields. `RunManifest.from_dict()` chấp nhận payload nested chuẩn và flat legacy input, nhưng luôn serialize thành nested `experiment`.

## Per-frame JSONL

- Lane points dùng normalized image coordinates `[0, 1]`; `LanePolyline` giữ role `left/right/other` và confidence. Hai field `left/right` được giữ để tương thích baseline cũ.
- Detection boxes dùng pixel-space `xmin, ymin, xmax, ymax`; `class_id` và `track_id` có thể `null`.
- Depth JSON chỉ giữ relative artifact path, shape, hash, `metric/relative`, units, valid ratio và optional uncertainty. Array lớn lưu bên ngoài dưới `.npz`/PNG.
- Risk giữ distance, relative speed, TTC, ego-path membership, score/level và reason codes. Object không closing có `ttc_seconds=null`.
- Timing tách preprocess, inference, postprocess, total; optional FPS và peak VRAM. Summary báo mean và p95 end-to-end latency.

## Compatibility rule

Reader phải reject unknown fields và unsupported `contract_version`. Thay đổi breaking tạo version mới; không silently reinterpret units, coordinate system hoặc null semantics.
