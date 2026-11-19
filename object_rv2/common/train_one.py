"""Train + validate ONE model under the locked protocol and write a machine-independent result JSON.

Usage:
  python train_one.py --weights yolov10n.pt --data <...>\\bdd100k_det_yolo\\data.yaml --out <...>\\results
  python train_one.py ... --resume          # continue an interrupted run (same out folder)
  python train_one.py ... --smoke           # 1 epoch on 1% data to check the machine (not a result)
Never overwrites a finished result_<model>.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROTOCOL = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def environment() -> dict:
    import torch
    import ultralytics

    env = {"python": sys.version.split()[0], "platform": platform.platform(), "torch": torch.__version__,
           "ultralytics": ultralytics.__version__, "cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        env.update(cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
                   gpu_mem_gb=round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1))
    return env


def training_finished(last: Path, best: Path) -> bool:
    """Ultralytics strips the optimizer from last.pt when training ends (final epoch or early stop)."""
    if not (last.is_file() and best.is_file()):
        return False
    import torch

    # weights_only=False is required: Ultralytics checkpoints pickle the model object. This file is our own
    # training output in this run folder, never a downloaded/untrusted file.
    ckpt = torch.load(last, map_location="cpu", weights_only=False)
    return ckpt.get("optimizer") is None


def run_name(weights: str) -> str:
    return Path(weights).stem + f"_seed{PROTOCOL['train']['seed']}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", required=True, help="yolov10n.pt | yolo11n.pt | yolov8n.pt (+ s variants)")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=None, help="override ONLY on OOM (recorded)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)

    from ultralytics import YOLO

    allowed = {w for m in PROTOCOL["machines"].values() for w in m["weights"]}
    if a.weights not in allowed:
        raise SystemExit(f"{a.weights} not in locked protocol: {sorted(allowed)}")
    name = run_name(a.weights) + ("_smoke" if a.smoke else "")
    a.out.mkdir(parents=True, exist_ok=True)
    result_path = a.out / f"result_{name}.json"
    if result_path.exists():
        print(f"already finished: {result_path}")
        return 0

    hp = dict(PROTOCOL["train"])
    overrides = {}
    if a.batch is not None and a.batch != hp["batch"]:
        overrides["batch"] = {"protocol": hp["batch"], "used": a.batch, "reason": "OOM override"}
        hp["batch"] = a.batch
    hp.pop("pretrained")
    if a.smoke:
        hp.update(epochs=1, fraction=0.01, patience=1)

    project = a.out / "runs"
    last = project / name / "weights" / "last.pt"
    best = project / name / "weights" / "best.pt"
    t0 = time.time()
    if training_finished(last, best):
        # Training ended earlier (final epoch or early stop) but val/JSON did not complete: only evaluate.
        print(f"training already finished for {name}; running validation only")
    elif a.resume and last.is_file():
        model = YOLO(str(last))
        # check_resume only re-applies keys passed explicitly, so pass the machine-specific ones again.
        model.train(resume=True, batch=hp["batch"], device=a.device, workers=a.workers)
    else:
        stale = project / name
        if stale.exists():  # crashed before first checkpoint: keep it, never overwrite
            stale.rename(project / f"{name}_incomplete_{int(time.time())}")
        model = YOLO(a.weights)  # official COCO-pretrained weights (auto-downloaded by Ultralytics)
        model.train(data=str(a.data), project=str(project), name=name, exist_ok=False, device=a.device,
                    workers=a.workers, verbose=True, plots=True, val=True, **hp)
    train_s = time.time() - t0

    best_model = YOLO(str(best))
    # Count params/FLOPs BEFORE val(): validation fuses Conv+BN in place and would lower the count.
    from ultralytics.utils.torch_utils import get_flops

    import copy

    imgsz = PROTOCOL["train"]["imgsz"]
    n_params = sum(p.numel() for p in best_model.model.parameters())
    gflops = float(get_flops(best_model.model, imgsz))
    # Fused (Conv+BN) copy = the inference graph; YOLOv10's training-only one-to-many head is dropped by fuse().
    # Verified 2026-10-02: fused counts reproduce the official Ultralytics params/FLOPs tables for all 6 models.
    fused_model = copy.deepcopy(best_model.model).fuse(verbose=False)
    n_params_fused = sum(p.numel() for p in fused_model.parameters())
    gflops_fused = float(get_flops(fused_model, imgsz))
    del fused_model
    v = PROTOCOL["val"]
    metrics = best_model.val(data=str(a.data), imgsz=v["imgsz"], batch=v["batch"], conf=v["conf"], iou=v["iou"],
                             split=v["split"], device=a.device, plots=True, project=str(project), name=name + "_val")
    names = best_model.names
    per_class = {names[int(c)]: float(m) for c, m in zip(metrics.box.ap_class_index, metrics.box.maps[metrics.box.ap_class_index])}
    weights_file = Path(a.weights)
    result = {
        "schema": "object-rv2-result-v1", "model": Path(a.weights).stem, "run_name": name, "smoke": a.smoke,
        "created_utc": datetime.now(timezone.utc).isoformat(), "environment": environment(),
        "protocol_sha256": sha256(HERE / "protocol.json"), "overrides": overrides,
        "pretrained_weights_sha256": sha256(weights_file) if weights_file.is_file() else None,
        "data_yaml": str(a.data),
        "metrics_val": {"mAP50": float(metrics.box.map50), "mAP50_95": float(metrics.box.map),
                        "precision": float(metrics.box.mp), "recall": float(metrics.box.mr),
                        "per_class_mAP50_95": per_class},
        "speed_ms_this_machine": {k: float(x) for k, x in metrics.speed.items()},
        "speed_note": "machine-specific; use benchmark_latency.py on one common machine for the paper table",
        "params": int(n_params), "gflops": gflops,
        "params_fused": int(n_params_fused), "gflops_fused": gflops_fused,
        "params_note": "params/gflops = checkpoint as loaded (YOLOv10 includes its training-only one-to-many head); "
                       "*_fused = deepcopy(model).fuse(): the inference graph, matches official tables; used for the paper table",
        "best_pt": {"path": str(best), "bytes": best.stat().st_size, "sha256": sha256(best)},
        "train_wall_s": round(train_s, 1),
    }
    result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"result": str(result_path), "mAP50_95": result["metrics_val"]["mAP50_95"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
