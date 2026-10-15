"""Train + validate ONE model (detection or -seg) under protocol/train_protocol_v1.json and write the result JSON the gate
checks (detection: object-rv2-result-v1 fields; segmentation: contracts/seg_result_v1.schema.json).

Usage:
  python train_handoff.py --model yolo11s --data <det data.yaml> --pack-zip <bdd100k_det_yolo_v2.zip> --out <work>/results
  python train_handoff.py --model yolo11s-seg --data <insseg data.yaml> --pack-zip <bdd100k_insseg_yolo_v1.zip> --out ...
  python train_handoff.py --model yolov10n --baseline-protocol baselines/yolov10n_baseline_protocol_v1.json ...
  ... --resume   continue an interrupted run (same --out)      ... --smoke   1 epoch on 1 % data (machine check, not a result)
Never overwrites a finished result_<model>_seed17.json. Logic follows object_rv2/common/train_one.py.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
PROTOCOL_FILE = PACKAGE / "protocol" / "train_protocol_v1.json"
PROTOCOL = json.loads(PROTOCOL_FILE.read_text(encoding="utf-8"))
DET = tuple(Path(w).stem for w in PROTOCOL["detection"]["models"])
SEG = tuple(Path(w).stem for w in PROTOCOL["segmentation"]["models"])


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def environment() -> dict:
    import torch
    import ultralytics
    env = {"python": sys.version.split()[0], "platform": platform.platform(), "torch": torch.__version__,
           "ultralytics": ultralytics.__version__, "cuda_available": torch.cuda.is_available(), "gpu": "cpu"}
    if torch.cuda.is_available():
        env.update(cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
                   gpu_mem_gb=round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1))
    return env


def this_machine() -> str | None:
    p = Path(__file__).with_name("THIS_MACHINE.json")
    return json.loads(p.read_text(encoding="utf-8")).get("machine") if p.is_file() else None


def training_finished(last: Path, best: Path) -> bool:
    if not (last.is_file() and best.is_file()):
        return False
    import torch
    # weights_only=False: Ultralytics checkpoints pickle the model; this is our own run output, not a download.
    return torch.load(last, map_location="cpu", weights_only=False).get("optimizer") is None


def _ap(metric) -> dict:
    return {"mAP50": float(metric.map50), "mAP50_95": float(metric.map), "precision": float(metric.mp), "recall": float(metric.mr)}


def _per_class(metric, ap_class_index, names) -> dict:
    """Only classes present in val (ap_class_index); absent classes are NOT filled with a mean."""
    return {names[int(c)]: float(metric.maps[int(c)]) for c in ap_class_index}


def build_result(*, model: str, name: str, smoke: bool, metrics, names, overrides: dict, pretrained_sha: str | None,
                 data_yaml: str, pack_sha: str, best: Path, params: dict, speed: dict, train_s: float, env: dict) -> dict:
    """Pure function (unit-tested with fake metrics): Ultralytics metrics -> gate result schema."""
    common = {"model": model, "run_name": name, "smoke": smoke, "created_utc": datetime.now(timezone.utc).isoformat(),
              "environment": env, "protocol_sha256": sha256(PROTOCOL_FILE), "overrides": overrides,
              "pretrained_weights_sha256": pretrained_sha, "data_yaml": data_yaml, "dataset_pack_sha256": pack_sha,
              "machine": this_machine(), "speed_ms_this_machine": speed,
              "speed_note": "machine-specific; final latency only from benchmark_latency.py on the common RTX 4060 laptop",
              **params, "best_pt": {"path": str(best), "bytes": best.stat().st_size, "sha256": sha256(best)},
              "train_wall_s": round(train_s, 1)}
    if model in SEG:
        return {"schema": "handoff-seg-result-v1", **common,
                "metrics_val": {"box": _ap(metrics.box), "mask": _ap(metrics.seg),
                                "per_class_mask_mAP50_95": _per_class(metrics.seg, metrics.ap_class_index, names),
                                "per_class_box_mAP50_95": _per_class(metrics.box, metrics.ap_class_index, names)}}
    box = metrics.box
    return {"schema": "object-rv2-result-v1", **common,
            "metrics_val": {**_ap(box), "per_class_mAP50_95": _per_class(box, box.ap_class_index, names)}}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI. Without --baseline-protocol, --model choices stay DET + SEG (byte-for-byte)."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--baseline-protocol", type=Path, default=None)
    known, _ = pre.parse_known_args(argv)
    choices = DET + SEG + (("yolov10n",) if known.baseline_protocol else ())
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=choices)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--pack-zip", type=Path, required=True, help="the pack zip the data.yaml came from (its sha256 is recorded)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=None, help="override ONLY on OOM (recorded)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--baseline-protocol", type=Path, default=None,
                    help="baseline-only protocol JSON; required to train yolov10n (checklist Baseline 1)")
    return ap.parse_args(argv)


def load_baseline_protocol(path: Path) -> dict:
    """Load baseline protocol and refuse if inherits_sha256 does not match current train_protocol_v1."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    actual = sha256(PROTOCOL_FILE)
    expected = doc.get("inherits_sha256")
    if expected != actual:
        raise SystemExit(f"{path}: inherits_sha256 {expected} != current {PROTOCOL_FILE.name} {actual}")
    return doc


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    baseline_doc = None
    if a.baseline_protocol:
        baseline_doc = load_baseline_protocol(a.baseline_protocol)
        if a.model != "yolov10n":
            raise SystemExit("--baseline-protocol requires --model yolov10n")
        if Path(baseline_doc.get("model", "")).stem != a.model:
            raise SystemExit(f"--model {a.model} != baseline protocol model {baseline_doc.get('model')}")

    want_root = "bdd100k_insseg_yolo" if a.model in SEG else "bdd100k_det_yolo"
    if want_root not in a.data.resolve().as_posix():
        raise SystemExit(f"{a.model} must train on the {want_root} pack, got {a.data}")
    side = a.pack_zip.with_suffix(".zip.sha256.json")
    pack_sha = json.loads(side.read_text(encoding="utf-8"))["sha256"] if side.is_file() else None
    if not pack_sha:
        raise SystemExit(f"missing {side}")
    data_marker = a.data.resolve().parent / ".pack_sha256"  # written by setup_pack.py after a verified extraction
    if not (data_marker.is_file() and data_marker.read_text(encoding="utf-8").strip() == pack_sha):
        raise SystemExit(f"{a.data} was not set up from {a.pack_zip.name} by setup_pack.py (.pack_sha256 missing or different); "
                         "never train on a dataset folder that was not extracted from the registered zip")

    name = f"{a.model}_seed{PROTOCOL['train']['seed']}" + ("_smoke" if a.smoke else "")
    a.out.mkdir(parents=True, exist_ok=True)
    result_path = a.out / f"result_{name}.json"
    if result_path.exists():
        done_sha = json.loads(result_path.read_text(encoding="utf-8")).get("dataset_pack_sha256")
        if done_sha != pack_sha:
            raise SystemExit(f"{result_path} was trained on another pack ({done_sha}); move {a.out} aside (never delete or overwrite) and re-run")
        print(f"already finished: {result_path}")
        return 0
    hp = dict(PROTOCOL["train"])
    hp.pop("pretrained")
    overrides = {}
    if a.batch is not None and a.batch != hp["batch"]:
        overrides["batch"] = {"protocol": hp["batch"], "used": a.batch, "reason": "OOM override"}
        hp["batch"] = a.batch
    if a.workers != 8:
        overrides["workers"] = {"used": a.workers}
    if a.smoke:
        hp.update(epochs=1, fraction=0.01, patience=1)
    project = a.out / "runs"
    last, best = project / name / "weights" / "last.pt", project / name / "weights" / "best.pt"
    weights = f"{a.model}.pt"
    run_marker = project / f"{name}.pack_sha256"  # which pack this run directory belongs to (checked before resume/reuse)
    if (project / name).exists() and not (run_marker.is_file() and run_marker.read_text(encoding="utf-8").strip() == pack_sha):
        raise SystemExit(f"{project / name} was not trained on {a.pack_zip.name} ({pack_sha}); move {a.out} aside (never delete) and re-run")
    project.mkdir(parents=True, exist_ok=True)
    run_marker.write_text(pack_sha, encoding="utf-8")

    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import get_flops

    t0 = time.time()
    if training_finished(last, best):
        print(f"training already finished for {name}; validation only")
    elif a.resume and last.is_file():
        YOLO(str(last)).train(resume=True, batch=hp["batch"], device=a.device, workers=a.workers)
    else:
        stale = project / name
        if stale.exists():  # crashed before the first checkpoint: keep it, never overwrite
            stale.rename(project / f"{name}_incomplete_{int(time.time())}")
        YOLO(weights).train(data=str(a.data), project=str(project), name=name, exist_ok=False, device=a.device,
                            workers=a.workers, verbose=True, plots=True, val=True, **hp)
    train_s = time.time() - t0
    pre = Path(weights)
    pretrained_sha = sha256(pre) if pre.is_file() else None

    best_model = YOLO(str(best))
    imgsz = PROTOCOL["train"]["imgsz"]
    params = {"params": sum(p.numel() for p in best_model.model.parameters()), "gflops": float(get_flops(best_model.model, imgsz))}
    fused = copy.deepcopy(best_model.model).fuse(verbose=False)  # inference graph (drops YOLOv10 one-to-many head)
    params.update(params_fused=sum(p.numel() for p in fused.parameters()), gflops_fused=float(get_flops(fused, imgsz)))
    del fused
    v = PROTOCOL["val"]
    metrics = best_model.val(data=str(a.data), imgsz=v["imgsz"], batch=v["batch"], conf=v["conf"], iou=v["iou"],
                             split=v["split"], device=a.device, plots=True, project=str(project), name=name + "_val")
    result = build_result(model=a.model, name=name, smoke=a.smoke, metrics=metrics, names=best_model.names, overrides=overrides,
                          pretrained_sha=pretrained_sha, data_yaml=str(a.data), pack_sha=pack_sha, best=best, params=params,
                          speed={k: float(x) for k, x in metrics.speed.items()}, train_s=train_s, env=environment())
    if baseline_doc is not None:
        # Same detection schema plus baseline markers; train/val copied from the locked protocol used to train.
        result["baseline_only"] = True
        result["baseline_protocol_sha256"] = sha256(a.baseline_protocol)
        result["train"] = dict(PROTOCOL["train"])
        result["val"] = dict(PROTOCOL["val"])
        result["classes"] = list(PROTOCOL["detection"]["classes"])
    result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    key = "mask" if a.model in SEG else None
    print(json.dumps({"result": str(result_path), "mAP50_95": result["metrics_val"][key]["mAP50_95"] if key else result["metrics_val"]["mAP50_95"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
