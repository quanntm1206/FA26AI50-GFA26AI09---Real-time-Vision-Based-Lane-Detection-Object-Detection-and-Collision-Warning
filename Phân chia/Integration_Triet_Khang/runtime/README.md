# Lane runtime (portable CLRNet-R18 + UFLD-R18)

Numpy / OpenCV / ONNX Runtime only. No torch, no CLRNet package, no compiled CUDA ops.

## Usage

```bash
python lane_runtime.py --images DIR   --roles ../quan_provides/lane_roles.json   --out lane_frames.jsonl [--onnx-dir DIR] [--fps 10] [--max-frames N]

python lane_runtime.py --video FILE   --roles ../quan_provides/lane_roles.json   --out lane_frames.jsonl [--onnx-dir DIR] [--fps 10] [--max-frames N]
```

`--out` must not already exist. `frame_id` is `<sequence_id>_<index:06d>`; timestamps come from `--fps` (default 10) for image dirs, or video PTS / FPS for video.

ONNX is resolved from the path recorded in `lane_roles.json`, else `<onnx-dir>/<model_id>.onnx`. SHA-256 is checked either way before the session is created. Providers: `CUDAExecutionProvider` then `CPUExecutionProvider`; the active provider is recorded on each frame.

## Outputs

One JSON line per frame matching `../contracts/lane_frame_v1.schema.json` (`lane-frame-v1`):

- `status`: `ok` | `no_lanes` | `model_unavailable`
- `lanes[]`: `lane_index`, `ego_side` (`ego_left` / `ego_right` / `other`), `confidence`, `points_px` in original image pixels
- `model`: `model_id`, `role`, `onnx_sha256`, `provider`, `fallback_reason`
- `timing_ms`: preprocess / inference / postprocess
- `domain_note`: CULane caveat + crop_top scaling note when applicable

Validate with:

```bash
python ../gates/lane_frames_check.py lane_frames.jsonl
```

## Fallback

Per `lane_roles.json` `fallback_policy`:

1. Try **CLRNet-R18** (`desktop_accuracy`).
2. If the ONNX is missing, SHA mismatches, or the session cannot be created → use **UFLD-R18** (`fallback`) and set `model.fallback_reason`.
3. If neither is valid → emit frames with `status=model_unavailable` (fail closed; empty `lanes`).

## Verified

Verified (2026-10-07, Claude): 1000 random CULane val images (seed 17), runtime on CPU ONNX Runtime vs the official ONNX
validation predictions (CUDA, F1 0.805599): lane count equal on 100 % of frames, 2907 lanes, mean |dx| 0.017 px,
p99 0.046 px, 99.9 % of lanes <= 1 px; worst lane 9 px = one extra bottom point from a CPU-vs-CUDA rounding flip of the
lane start (decoder alone matches the official fixtures to 2e-5 px). All 1000 frames pass `lane_frames_check`.

## Domain caveat

Validated on **CULane only** (CLRNet ONNX val F1 ≈ 0.806, UFLD ≈ 0.740). Not validated on this team's real video.

For non-CULane resolutions, CLRNet uses `crop_top = round(H * 270 / 590)` (native CULane is 270 on 590). That formula is stated in each frame's `domain_note`.

# Perception runtime (Object + vehicle type + Lane)

One command for Khang's depth/fusion prototype: dash-cam video or image folder →
`track_frames.jsonl` and/or `lane_frames.jsonl` with **identical** `frame_id` /
`timestamp_ns`, plus `run_manifest.json` and optional `overlay.mp4`.

## Usage

```bash
python perception_runtime.py --images DIR --out-dir OUT   --det-result result_yolov10s_seed17.json   --vt-car-result result_yolo11s-cls-car_seed17.json   --vt-truck-result result_yolo11s-cls-truck_seed17.json   --lane-roles ../quan_provides/lane_roles.json   --onnx-dir DIR --fps 10 --overlay

python perception_runtime.py --video FILE.mp4 --out-dir OUT   --det-result result_yolov10s_seed17.json   --lane-roles ../quan_provides/lane_roles.json
```

At least one of `--det-result` / `--lane-roles` is required (object-only or lane-only OK).
`--camera-profile PATH` + `--corridor on|off` (default **on**) + `--horizon objects|off` (default **objects**; per-frame pitch from car boxes, active only with corridor) + `--roi-mode tag|skip-extras` (default **tag**; `skip-extras` measured no gain, see KHANG_DEPTH_INTEGRATION.md) enable `corridor_frames.jsonl` when det+lane+camera are all present (otherwise silently off; manifest records `corridor`/`corridor_reason`/`horizon`/`roi_mode`). `--corridor-cold-width-m` / `--curvature-mode straight|hold_shape|ego_motion` (default `hold_shape`) tune the ego corridor. Example:

```bash
python perception_runtime.py --video drive.mp4 --out-dir OUT \
  --det-result result_yolov8s_seed17.json \
  --lane-roles ../quan_provides/lane_roles.json --onnx-dir DIR \
  --camera-profile ../quan_provides/camera_profiles/a73/20261004_124656.json --corridor on --roi-mode tag
```

Object tracking flags (defaults from `protocol/tracking_protocol_v2.json`): `--conf` (default 0.25),
`--imgsz` (default 960), `--tracker` (`bytetrack`|`botsort`, default botsort). Values are written into
`run_manifest.json` (`imgsz` / `conf` / `tracker` and `models.det`). See `../machine/TRACKING.md`.
`--two-wheeler on|off` (default **on**): after tracking, emit optional `two_wheelers[]` on each track-frame row (rider/pedestrian + motorcycle/bicycle unit; see `../contracts/class_mapping_v2.json`). Recorded in `run_manifest.json` as `two_wheeler`. Fusion should range/TTC per unit using the vehicle contact point and `size_prior` `two_wheeler_units` (VN: treat `subtype` as a hint only).
`--mask-result result_yolov8s-seg_seed17.json` (detect detectors only): run the seg model with protocol v2 `masks.inference` (`predict`, never `track`) and attach masks to tracked boxes (same BDD label, IoU ≥ 0.5, greedy one-to-one; polygon clipped to the det box). Rejected if the detector is itself `-seg` (keep its own masks). Mask latency goes to `timing_ms.mask_p50/p95` and `models.mask` in `run_manifest.json` — never into `timing_ms.postprocess` of the track row.
`--out-dir` must not already exist; the tool writes `<out-dir>.partial/` then renames on success.
Empty image folders fail before any output directory is created.

Frames are decoded one at a time (generator); peak memory does not grow with clip length.
Progress: one stderr line every 100 frames (`frames=N object_ms_p50=... lane_ms_p50=...`).

Video timestamps use `CAP_PROP_POS_MSEC` when > 0; otherwise `index / fps` with the video's
`CAP_PROP_FPS` if > 0, else `--fps`. Timestamps are forced strictly increasing.

## Outputs

| File | Schema |
|------|--------|
| `track_frames.jsonl` | `track-frame-v1` (ByteTrack + optional `vehicle_type` + optional `two_wheelers`) |
| `lane_frames.jsonl` | `lane-frame-v1` |
| `run_manifest.json` | `perception-run-v1` (models, timing p50/p95, sha256 of stream/overlay outputs — not of itself) |
| `corridor_frames.jsonl` | `corridor_frame_v1` (only when corridor active) |
| `overlay.mp4` | only with `--overlay` (boxes `label#track_id`, ego lane polylines, corridor polys) |

## How Khang joins streams

Join object and lane on `frame_id` (and/or `timestamp_ns`). Both streams are emitted from the
same decoded frame, so IDs and timestamps match 1:1 when both models are enabled.

## Caveats

- Lane is validated on **CULane only** (see Lane runtime section above); not validated on this team's real video.
- Optional `two_wheelers[]`: one fusion unit per rider+bike group; use vehicle `contact_point_px` and `two_wheeler_units` size prior. `subtype` is a hint only on Vietnamese scooters.
- `vehicle_type` may be JSON `null` (unknown / below threshold) → fusion should fall back to the class-level size prior.
- Default `--vt-mode track`: classify each car/truck track on its first frame, then at most once every 5 appearances; stop after 3 agreeing non-null decisions. Output is the label with largest summed confidence (mean conf of that label); null until the first kept decision. Detector label car↔truck resets votes; tracks unseen for 60 frames are forgotten. `--vt-mode frame` keeps the old per-frame classify. Mode + params go to `run_manifest.json` (`vehicle_type_mode` / `models.vehicle_type`).
- Detector `model.track` and vehicle_type `predict` use FP16 when `tracking_protocol_v2.detector.inference.half` is true (recorded as `half` in `run_manifest.json` / `models.det`; Ultralytics ignores half on CPU).

## Known limits (real-data check 2026-10-07)

- KITTI Tracking 0000 (154 frames, 1242x375): object stream identical to `machine/track_tools.py export` (154/154 frames, same labels/boxes/track_ids); vehicle_type on 264 of 651 car boxes (others null = below 48 px or confidence < 0.7).
- Lane: CLRNet is trained on CULane (1640x590). On KITTI it reports a lane in 67/154 frames, including false "ego" lanes on streets without markings -> treat lane output outside CULane-like highway/urban footage as unvalidated; Khang's fusion must not use lane relation for warnings without its own check.
- Wall FPS measured 4.0 while another training job shared the GPU and lane ran on CPU — not a latency result.


# Lane ground (camera profile + ground-plane boundaries)

Projects ego lane polylines from `lane_frame_v1` onto the ground plane (metres) using
`CameraProfile` + `project_image_points_to_ground`.

## Usage

```bash
python lane_ground.py kitti-profiles --calib-dir KITTI/Tracking/training/calib \
  --image-dir KITTI/Tracking/training/image_02 --out-dir camera_profiles/

python lane_ground.py project --lane-frames lane_frames.jsonl --camera cam.json \
  --out lane_ground.jsonl
```

`--out` / existing profile JSON paths refuse overwrite. Schema:
`../contracts/camera_profile_v1.schema.json` (`camera-profile-v1`).

## KITTI profile facts

- Intrinsics from official calib `P2:` (rectified → distortion zeros).
- Height 1.65 m (Geiger et al. 2013, IJRR,
  https://www.cvlibs.net/publications/Geiger2013IJRR.pdf).
- Pitch/yaw/roll 0 (cameras mounted approximately level with the ground plane,
  https://www.cvlibs.net/datasets/kitti/setup.php).
- `camera_offset_from_vehicle_center_m = 0` → ranges are from the camera.
- BDD100K has no per-video calibration → no lane relation / ground-contact cue on BDD
  unless Khang calibrates a profile for that camera.

`lane_row_to_ground` returns left/right boundary points `[[x,y],...]` (x forward, y left),
`valid`, and reason codes (`IMAGE_SIZE_MISMATCH`, `LANE_STATUS_*`, `MISSING_EGO_*`,
`BOUNDARY_ORDER`). Helper `detection_ground_contact` projects a detection's
`contact_point_px` for TrackFootprint (longitudinal_m=x, lateral_m=y).

# Parallel perception (real-time Object + Lane + Depth)

Streaming, multi-threaded scheduler (imports `object_rv2.parallel_pipeline.parallel_runner`;
does not modify it). One worker thread per model; `--every MODEL=N` reuses the latest
output for skipped frames (same semantics as parallel_runner). Object must run every
frame (ByteTrack state) — `--every object=N` with N>1 is rejected.
Optional mask worker (`--mask-result`): backend name `mask`, runs every frame by default; `--every mask=N` allowed. Masks attach only on frames where the worker ran (never reused from an older frame — a stale mask is worse than none). The object JSONL row is written after object and mask outputs of that frame are fused. Latency: `report.json` `mask_latency_ms` / `per_model_infer_ms.mask` and `run_manifest.json` `timing_ms.mask_p50/p95`.

## Usage

```bash
python parallel_perception.py --images DIR --out-dir OUT \
  --det-result result_yolov10s_seed17.json \
  --vt-car-result result_yolo11s-cls-car_seed17.json \
  --vt-truck-result result_yolo11s-cls-truck_seed17.json \
  --lane-roles ../quan_provides/lane_roles.json --onnx-dir DIR \
  --camera camera_profiles/0000.json \
  --depth depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf \
  --every depth=3 --source-fps 10 --device 0 \
  --max-inflight 2 --warmup 10 \
  --fusion-hook package.module:function --stale-ms 300
```

`--out-dir` must not exist (writes `<out>.partial/` then renames). Frames are fed lazily
(no full-video buffer). Use `--no-depth` to skip depth. `--camera` enables `parallel/lane_ground.jsonl` and (with det+lane+`--corridor on`) `parallel/corridor_frames.jsonl`. Same corridor flags as sequential: `--corridor`, `--horizon`, `--roi-mode`, `--corridor-cold-width-m`, `--curvature-mode`. `--fusion-hook` enables `parallel/track_range_risk.jsonl`; the hook receives `frame_info["corridor"]`.
`--warmup N` (default 10) runs each backend N times on the first frame before timing; those calls are not written to JSONL and are not counted in the report. Object warm-up uses `model.predict` (or resets the tracker) so ByteTrack ids start fresh on the real run.

### Live camera vs offline evaluation

With `--source-fps > 0`, `--max-inflight` defaults to 2 (override with the flag; `0` = queue every frame). When that many frames are still unfused, newer camera frames are **dropped**: they get no rows in any JSONL, and the report records `dropped_frames` / `offered_frames`. For a live camera this is correct — stale frames must not drive warnings. For offline evaluation / throughput measurement, use `--source-fps 0` (default `--max-inflight 0`) so every frame is processed.

## Outputs

| File | Notes |
|------|--------|
| `parallel/track_frames.jsonl` | every frame (object) |
| `parallel/lane_frames.jsonl` | only frames where lane actually ran |
| `parallel/lane_ground.jsonl` | only with `--camera`, only when lane ran |
| `parallel/track_range_risk.jsonl` | only with `--fusion-hook` |
| `parallel/corridor_frames.jsonl` | only when corridor active (det+lane+camera) |
| `parallel/report.json` | `object-rv2-parallel-v3` + summarize(parallel) |
| `run_manifest.json` | `perception-run-v1` + `"mode": "parallel"` + `every` |

## Fusion hook contract

`hook(frame, track_row, lane_row, lane_ground, depth, ages_ms) -> list[dict]`

- `frame`: `{frame_id, timestamp_ns, image_wh, corridor?}` — `corridor` is a `corridor_frame_v1` row or `null` (bins / `source` / `confidence` / adjacent exists)
- `lane_row` / `lane_ground` / `depth` may be from an earlier frame (see `ages_ms`)
- `depth`: `{"map": float32 HxW metres, "input_wh", "frame_wh", "frame_id"}`
- Returned rows are appended to `track_range_risk.jsonl` unchanged
- Exceptions → reason code `FUSION_HOOK_ERROR` for that frame; run continues. The first exception prints a full traceback to stderr; later ones print one line each (max 20 lines).

Template (returns `[]`, documents INTERFACES.md steps): `example_fusion_hook.py:hook`.

Exact CLI for Khang on a KITTI sequence with camera profile:

```bash
python "Phân chia/Integration_Triet_Khang/runtime/parallel_perception.py" \
  --images /path/to/KITTI/tracking/training/image_02/0000 \
  --out-dir /path/to/out_kitti_0000 \
  --det-result /path/to/result_<det>_seed17.json \
  --lane-roles "Phân chia/Integration_Triet_Khang/quan_provides/lane_roles.json" \
  --onnx-dir /path/to/onnx \
  --camera /path/to/camera_profiles/0000.json \
  --every depth=3 --source-fps 10 --device 0 \
  --fusion-hook your_pkg.fusion:hook
```


## TensorRT engines (optional)

Engines are **GPU/driver specific** — build on the machine that will run them; never copy `.engine` files between machines.

Build on your GPU (from the integration venv):

```bash
python "../machine/exp/trt_export.py"   --weights /path/to/best.pt --task detect --imgsz 960   --data /path/to/bdd100k_det_yolo/data.yaml --out /path/to/trt_out
```

This writes `best.engine` next to the weights and a sidecar `best.engine.json` (`weights_sha256`, `imgsz`, `half`, `gpu_name`, `tensorrt_version`, `ultralytics_version`, `created_utc`). The sidecar `imgsz` must be the protocol size (960); runtimes refuse otherwise.

Use at runtime:

```bash
python perception_runtime.py --images DIR --out-dir OUT   --det-result result_<model>_seed17.json --det-engine /path/to/best.engine

python parallel_perception.py --images DIR --out-dir OUT   --det-result result_<model>_seed17.json --det-engine /path/to/best.engine   --mask-result result_yolov8s-seg_seed17.json --mask-engine /path/to/seg.engine
```

`track_tools export` accepts the same `--det-engine` / `--mask-engine` flags. Result JSON is still read for `model_id` / weights sha; the manifest records `engine_sha256` and `engine_built_on` `{gpu, tensorrt}` from the sidecar.

### Measured gain (RTX 5060 Ti, PROVISIONAL)

| Task | .pt p50 | .engine p50 | mAP delta (1000 BDD val) |
|------|---------|-------------|---------------------------|
| detect | 6.4 ms | 4.3 ms | mAP50-95 −0.0014 |
| seg | 8.0 ms | 5.3 ms | box mAP −0.0025 |
