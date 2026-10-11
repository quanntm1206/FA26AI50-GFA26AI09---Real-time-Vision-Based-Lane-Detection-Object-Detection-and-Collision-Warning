"""Run the handoff real-time runtime (det + track + vehicle type + lane + depth) with the geodepth fusion hook.

Usage: python scripts/run_parallel.py --seq 0000 [--residual-key b_export] [--tag final]
Writes outputs/<stamp>_par_<seq>_<tag>/ (runtime outputs + hook depth maps).
"""
from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys
from pathlib import Path

from geodepth.config import PROJECT_ROOT, load_yaml, paths
from geodepth.io import new_run_dir, run_path, sha256_file


def hf_weights_sha(model_id: str) -> str:
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    hits = glob.glob(str(hub / f"models--{model_id.replace('/', '--')}" / "snapshots" / "*" / "model.safetensors"))
    if not hits:
        raise FileNotFoundError(f"weights of {model_id} not in HF cache {hub}")
    return sha256_file(hits[0])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--residual-key", default=None, help="configs/runs.yaml key of the exported residual (method B)")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--source-fps", type=float, default=None)
    args = ap.parse_args()
    cfg = load_yaml(PROJECT_ROOT / "configs" / "data" / "kitti_tracking.yaml")
    p = paths()
    pkg = p["handoff_root"] / "Phân chia" / "Integration_Triet_Khang"
    models = p["handoff_models"]
    run = new_run_dir(p["outputs"], f"par_{args.seq}_{args.tag}")
    out = run / "runtime"  # runtime refuses an existing out-dir
    env = dict(os.environ)
    env.update({
        "GEODEPTH_SIZE_PRIOR": str(run_path("size_prior_v1") / "size_prior_v1.json"),
        "GEODEPTH_CAMERA": str(Path(cfg["camera_profiles"]) / f"{args.seq}.json"),
        "GEODEPTH_RESIDUAL": str(run_path(args.residual_key) / "b_residual.json") if args.residual_key else "",
        "GEODEPTH_HOOK_OUT": str(run / "hook"),
        "GEODEPTH_DEPTH_SHA": hf_weights_sha(cfg["runtime"]["depth_model_id"]),
        "PYTHONPATH": os.pathsep.join([str(pkg), env.get("PYTHONPATH", "")]),
    })
    cmd = [sys.executable, str(pkg / "runtime" / "parallel_perception.py"),
           "--images", str(Path(cfg["root"]) / "training" / "image_02" / args.seq), "--out-dir", str(out),
           "--det-result", str(models / "result_yolov10s_seed17.json"),
           "--vt-car-result", str(models / "result_yolo11s-cls-car_seed17.json"),
           "--vt-truck-result", str(models / "result_yolo11s-cls-truck_seed17.json"),
           "--lane-roles", str(pkg / "quan_provides" / "lane_roles.json"), "--onnx-dir", str(models / "lane_onnx"),
           "--camera", env["GEODEPTH_CAMERA"], "--every", cfg["runtime"]["every"],
           "--source-fps", str(args.source_fps if args.source_fps is not None else cfg["runtime"]["source_fps"]),
           "--fusion-hook", "khang.fusion_hook:hook"]
    with (run / "runtime.log").open("w", encoding="utf-8") as log:
        rc = subprocess.call(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=str(pkg / "runtime"))
    print(run, "exit", rc)
    sys.exit(rc)


if __name__ == "__main__":
    main()
