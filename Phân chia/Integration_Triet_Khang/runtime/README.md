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
