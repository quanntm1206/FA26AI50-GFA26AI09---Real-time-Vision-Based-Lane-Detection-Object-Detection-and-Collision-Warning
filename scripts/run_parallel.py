"""Run the full pipeline in the handoff real-time runtime: object (YOLOv10s + ByteTrack + vehicle type) + lane (CLRNet)
+ depth (Depth Anything V2) + geodepth fusion hook (distance, TTC, lane relation, warning).

Usage:
  python scripts/run_parallel.py --seq 0000 --tag demo                       # KITTI Tracking sequence
  python scripts/run_parallel.py --images DIR --camera cam.json --tag mycam  # any image folder
  python scripts/run_parallel.py --video clip.mp4 --camera cam.json --tag mycam
Defaults: size prior + model B from results/ (committed), weights from $HANDOFF_MODELS, runtime from the handoff repo.
Extra flags are passed to the runtime unchanged, e.g. `--corridor off`.
Writes <out-root>/<stamp>_par_<name>_<tag>/{runtime/, hook/, runtime.log}.
"""

from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys
from pathlib import Path

from geodepth.config import PROJECT_ROOT, load_yaml, paths, require
from geodepth.io import new_run_dir, sha256_file

RESULTS = PROJECT_ROOT / "results"
DEFAULT_SIZE_PRIOR = RESULTS / "submission_meta" / "size_prior_v1.json"
DEFAULT_RESIDUAL = RESULTS / "model" / "b_shape_ens_48_b_residual.json"


def hf_weights_sha(model_id: str) -> str:
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    hits = glob.glob(str(hub / f"models--{model_id.replace('/', '--')}" / "snapshots" / "*" / "model.safetensors"))
    if not hits:  # first run downloads the model; DEP-01 then needs a re-run to record the real sha
        print(f"note: {model_id} not yet in HF cache {hub}; depth weights sha recorded as zeros", file=sys.stderr)
        return "0" * 64
    return sha256_file(hits[0])


def kitti_camera(cfg: dict, seq: str) -> Path:
    root = cfg.get("camera_profiles") or str(PROJECT_ROOT / "configs" / "camera" / "kitti_tracking")
    return Path(root) / f"{seq}.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--seq", help="KITTI Tracking sequence id (uses $KITTI_TRACKING_ROOT and the KITTI camera profile)"
    )
    src.add_argument("--images", help="folder of frames")
    src.add_argument("--video", help="video file")
    ap.add_argument(
        "--camera", help="camera_profile_v1 JSON (required for --images/--video; enables lane-on-ground and ground cue)"
    )
    ap.add_argument("--size-prior", default=str(DEFAULT_SIZE_PRIOR))
    ap.add_argument(
        "--residual", default=str(DEFAULT_RESIDUAL), help="model B export; '' = geometric prior only (method A)"
    )
    ap.add_argument("--profile", default="v1_pkg07", help="runtime profile in configs/data/kitti_tracking.yaml")
    ap.add_argument("--tag", default="run")
    ap.add_argument(
        "--source-fps", type=float, default=None, help="10 for KITTI, 30 for a camera; 0 = process every frame"
    )
    ap.add_argument("--out-root", default=None, help="default: $GEODEPTH_OUTPUTS or <project>/outputs")
    args, runtime_extra = ap.parse_known_args()  # unknown flags go to parallel_perception.py (e.g. --corridor off)

    cfg = load_yaml(PROJECT_ROOT / "configs" / "data" / "kitti_tracking.yaml")
    p = paths()
    pkg = p["handoff_root"] / "Phân chia" / "Integration_Triet_Khang"
    models = require("handoff_models", "HANDOFF_MODELS")
    if args.seq:
        source = [
            "--images",
            str(require("kitti_tracking", "KITTI_TRACKING_ROOT") / "training" / "image_02" / args.seq),
        ]
        camera, name = Path(args.camera) if args.camera else kitti_camera(cfg, args.seq), args.seq
    else:
        if not args.camera:
            ap.error("--camera is required with --images/--video (see docs: camera_profile_v1)")
        source = ["--images", args.images] if args.images else ["--video", args.video]
        camera, name = Path(args.camera), Path(args.images or args.video).stem
    if not camera.is_file():
        ap.error(f"camera profile not found: {camera}")
    run = new_run_dir(Path(args.out_root) if args.out_root else p["outputs"], f"par_{name}_{args.tag}")
    env = dict(os.environ)
    env.update(
        {
            "GEODEPTH_SIZE_PRIOR": str(Path(args.size_prior)),
            "GEODEPTH_CAMERA": str(camera),
            "GEODEPTH_RESIDUAL": str(Path(args.residual)) if args.residual else "",
            "GEODEPTH_HOOK_OUT": str(run / "hook"),
            "GEODEPTH_DEPTH_SHA": hf_weights_sha(cfg["runtime"]["depth_model_id"]),
            "PYTHONPATH": os.pathsep.join([str(pkg), env.get("PYTHONPATH", "")]),
        }
    )
    fps = args.source_fps if args.source_fps is not None else cfg["runtime"]["source_fps"]
    prof = cfg["profiles"][args.profile]
    model_args = [
        "--det-result",
        str(models / prof["det_result"]),
        "--vt-car-result",
        str(models / prof["vt_car_result"]),
        "--vt-truck-result",
        str(models / prof["vt_truck_result"]),
    ]
    if prof.get("mask_result"):
        model_args += ["--mask-result", str(models / prof["mask_result"])]
    missing = [a for a in model_args[1::2] if not Path(a).is_file()]
    if missing:
        ap.error(f"profile {args.profile}: model files not found in HANDOFF_MODELS: {missing}")
    cmd = [
        sys.executable,
        str(pkg / "runtime" / "parallel_perception.py"),
        *source,
        "--out-dir",
        str(run / "runtime"),
        *model_args,
        "--lane-roles",
        str(pkg / "quan_provides" / "lane_roles.json"),
        "--onnx-dir",
        str(models / "lane_onnx"),
        "--camera",
        str(camera),
        "--every",
        cfg["runtime"]["every"],
        "--source-fps",
        str(fps),
        "--fusion-hook",
        "khang.fusion_hook:hook",
        *prof["runtime_flags"],
        *runtime_extra,
    ]
    with (run / "runtime.log").open("w", encoding="utf-8") as log:
        rc = subprocess.call(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=str(pkg / "runtime"))
    print(run, "exit", rc)
    sys.exit(rc)


if __name__ == "__main__":
    main()
