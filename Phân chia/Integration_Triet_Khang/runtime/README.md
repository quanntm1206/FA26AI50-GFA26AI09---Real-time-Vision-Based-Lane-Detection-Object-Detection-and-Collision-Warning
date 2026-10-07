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
`--out-dir` must not already exist; the tool writes `<out-dir>.partial/` then renames on success.
Empty image folders fail before any output directory is created.

Frames are decoded one at a time (generator); peak memory does not grow with clip length.
Progress: one stderr line every 100 frames (`frames=N object_ms_p50=... lane_ms_p50=...`).

Video timestamps use `CAP_PROP_POS_MSEC` when > 0; otherwise `index / fps` with the video's
`CAP_PROP_FPS` if > 0, else `--fps`. Timestamps are forced strictly increasing.

## Outputs

| File | Schema |
|------|--------|
| `track_frames.jsonl` | `track-frame-v1` (ByteTrack + optional `vehicle_type`) |
| `lane_frames.jsonl` | `lane-frame-v1` |
| `run_manifest.json` | `perception-run-v1` (models, timing p50/p95, sha256 of stream/overlay outputs — not of itself) |
| `overlay.mp4` | only with `--overlay` (boxes `label#track_id`, ego lane polylines) |

## How Khang joins streams

Join object and lane on `frame_id` (and/or `timestamp_ns`). Both streams are emitted from the
same decoded frame, so IDs and timestamps match 1:1 when both models are enabled.

## Caveats

- Lane is validated on **CULane only** (see Lane runtime section above); not validated on this team's real video.
- `vehicle_type` may be JSON `null` (unknown / below threshold) → fusion should fall back to the class-level size prior.

## Known limits (real-data check 2026-10-07)

- KITTI Tracking 0000 (154 frames, 1242x375): object stream identical to `machine/track_tools.py export` (154/154 frames, same labels/boxes/track_ids); vehicle_type on 264 of 651 car boxes (others null = below 48 px or confidence < 0.7).
- Lane: CLRNet is trained on CULane (1640x590). On KITTI it reports a lane in 67/154 frames, including false "ego" lanes on streets without markings -> treat lane output outside CULane-like highway/urban footage as unvalidated; Khang's fusion must not use lane relation for warnings without its own check.
- Wall FPS measured 4.0 while another training job shared the GPU and lane ran on CPU — not a latency result.
