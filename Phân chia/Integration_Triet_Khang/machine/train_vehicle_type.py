"""Train + evaluate ONE vehicle body-type classifier head (protocol/vehicle_type_protocol_v1.json) -> result JSON for VTC-01.

Usage:
  python train_vehicle_type.py --head car   --data <work>/datasets/car_type_cls   --pack-zip <car_type_cls_v2.zip>   --out <work>/results
  python train_vehicle_type.py --head truck --data <work>/datasets/truck_type_cls --pack-zip <truck_type_cls_v2.zip> --out <work>/results
  ... --resume   continue an interrupted run (same --out)      ... --smoke   1 epoch on 1 % data (machine check, not a result)
--data is the extracted pack root (setup_pack.py writes .pack_sha256 there). Evaluation predicts EVERY val image with best.pt and
reports top-1/top-5, per-class accuracy, per-class count and the confusion matrix (rows = true class, columns = predicted).
Never overwrites a finished result; refuses runs/results that belong to another pack.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from train_handoff import PACKAGE, environment, sha256, this_machine, training_finished

VT_FILE = PACKAGE / "protocol" / "vehicle_type_protocol_v1.json"  # train_protocol_v1.json is frozen (detection results pin its sha)
VT = json.loads(VT_FILE.read_text(encoding="utf-8"))


def evaluate(predict, classes: list[str], val_dir: Path, batch: int = 64) -> dict:
    """predict(list[Path]) -> list[(top1_name, top5_names)]. Pure bookkeeping, unit-tested with a fake predictor."""
    idx = {c: i for i, c in enumerate(classes)}
    cm = [[0] * len(classes) for _ in classes]
    hit1 = hit5 = n = 0
    for c in classes:
        files = sorted((val_dir / c).glob("*.jpg"))
        for i in range(0, len(files), batch):
            for top1, top5 in predict(files[i:i + batch]):
                cm[idx[c]][idx[top1]] += 1
                hit1 += top1 == c
                hit5 += c in top5
                n += 1
    per_n = {c: sum(cm[idx[c]]) for c in classes}
    per_acc = {c: (cm[idx[c]][idx[c]] / per_n[c] if per_n[c] else 0.0) for c in classes}
    return {"top1": hit1 / n if n else 0.0, "top5": hit5 / n if n else 0.0, "n_val": n,
            "per_class_accuracy": per_acc, "per_class_n": per_n, "confusion_matrix": cm,
            "mean_class_accuracy": sum(per_acc.values()) / len(classes) if classes else 0.0}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--head", required=True, choices=sorted(VT["heads"]))
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--pack-zip", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=None, help="override ONLY on OOM (recorded)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)

    root = a.data.resolve()
    side = a.pack_zip.with_suffix(".zip.sha256.json")
    pack_sha = json.loads(side.read_text(encoding="utf-8"))["sha256"] if side.is_file() else None
    if not pack_sha:
        raise SystemExit(f"missing {side}")
    marker = root / ".pack_sha256"
    if not (marker.is_file() and marker.read_text(encoding="utf-8").strip() == pack_sha):
        raise SystemExit(f"{root} was not set up from {a.pack_zip.name} by setup_pack.py (.pack_sha256 missing or different)")
    head = VT["heads"][a.head]
    model_id, weights = head["run_name"], head["weights"]
    classes = sorted(d.name for d in (root / "train").iterdir() if d.is_dir())
    if classes != sorted(d.name for d in (root / "val").iterdir() if d.is_dir()) or classes != head["classes"]:
        raise SystemExit(f"pack class folders {classes} != protocol head classes {head['classes']}")

    name = f"{model_id}_seed{VT['train']['seed']}" + ("_smoke" if a.smoke else "")
    a.out.mkdir(parents=True, exist_ok=True)
    result_path = a.out / f"result_{name}.json"
    if result_path.exists():
        if json.loads(result_path.read_text(encoding="utf-8")).get("dataset_pack_sha256") != pack_sha:
            raise SystemExit(f"{result_path} was trained on another pack; move {a.out} aside (never delete or overwrite) and re-run")
        print(f"already finished: {result_path}")
        return 0
    hp = dict(VT["train"])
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
    run_marker = project / f"{name}.pack_sha256"
    if (project / name).exists() and not (run_marker.is_file() and run_marker.read_text(encoding="utf-8").strip() == pack_sha):
        raise SystemExit(f"{project / name} was not trained on {a.pack_zip.name}; move {a.out} aside (never delete) and re-run")
    project.mkdir(parents=True, exist_ok=True)
    run_marker.write_text(pack_sha, encoding="utf-8")

    from ultralytics import YOLO

    t0 = time.time()
    if training_finished(last, best):
        print(f"training already finished for {name}; evaluation only")
    elif a.resume and last.is_file():
        YOLO(str(last)).train(resume=True, batch=hp["batch"], device=a.device, workers=a.workers)
    else:
        stale = project / name
        if stale.exists():
            stale.rename(project / f"{name}_incomplete_{int(time.time())}")
        YOLO(weights).train(data=str(root), project=str(project), name=name, exist_ok=False, device=a.device,
                            workers=a.workers, verbose=True, plots=True, val=True, **hp)
    train_s = time.time() - t0
    pre = Path(weights)

    model = YOLO(str(best))
    names = model.names

    def predict(paths: list[Path]):
        out = []
        for r in model.predict([str(p) for p in paths], imgsz=hp["imgsz"], device=a.device, verbose=False):
            out.append((names[int(r.probs.top1)], [names[int(i)] for i in r.probs.top5]))
        return out

    if sorted(names.values()) != classes:
        raise SystemExit(f"model classes {sorted(names.values())} != pack classes {classes}")
    metrics = evaluate(predict, classes, root / "val")
    result = {"schema": "vehicle-type-result-v2", "model": model_id, "head": a.head, "run_name": name, "smoke": a.smoke,
              "applies_to_detector_classes": head["applies_to_detector_classes"],
              "created_utc": datetime.now(timezone.utc).isoformat(), "environment": environment(),
              "protocol_sha256": sha256(VT_FILE), "overrides": overrides, "dataset_pack_sha256": pack_sha,
              "pretrained_weights_sha256": sha256(pre) if pre.is_file() else None, "machine": this_machine(), "classes": classes,
              "params": sum(p.numel() for p in model.model.parameters()), "metrics_val": metrics,
              "best_pt": {"path": str(best), "bytes": best.stat().st_size, "sha256": sha256(best)}, "train_wall_s": round(train_s, 1)}
    result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"result": str(result_path), "top1": metrics["top1"], "mean_class_accuracy": metrics["mean_class_accuracy"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
