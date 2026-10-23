"""C3 (professor-check round 1): extra seeds for a protocol baseline (default YOLOv10-N, seeds 29 and 43).
Identical hyperparameters to object_rv2/common/protocol.json `train` (seed is the ONLY change; workers is the allowed
override) and the same protocol `val`. Resumes from last.pt; skips seeds whose result json exists. Runs inside the
existing fa26ai71-d4 image (see C3_AGENT.md).

  python c3_baseline_seeds.py --model yolov10n --data /data/bdd100k_det_yolo/data_container.yaml \
      --protocol /repo/object_rv2/common/protocol.json --out /out 29 43
"""
import argparse, hashlib, json, time
from pathlib import Path

from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="yolov10n")
ap.add_argument("--data", required=True)
ap.add_argument("--protocol", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("seeds", nargs="*", type=int, default=[29, 43])
a = ap.parse_args()

P = json.loads(Path(a.protocol).read_text(encoding="utf-8"))
OUT = Path(a.out)
for seed in a.seeds:
    name = f"{a.model}_seed{seed}"; res = OUT / f"result_{name}.json"; run = OUT / "runs" / name
    if res.exists():
        print("done already", res); continue
    hp = dict(P["train"]); hp.pop("pretrained", None); hp["seed"] = seed
    last, best, csv = run / "weights/last.pt", run / "weights/best.pt", run / "results.csv"
    t0 = time.time()
    done = len(csv.read_text().splitlines()) - 1 if csv.exists() else 0
    if last.exists() and done < hp["epochs"] and not best.exists() or (last.exists() and 0 < done < hp["epochs"]):
        YOLO(str(last)).train(resume=True)
    elif not best.exists():
        YOLO(f"{a.model}.pt").train(data=a.data, project=str(OUT / "runs"), name=name, exist_ok=False,
                                    workers=a.workers, verbose=True, plots=True, val=True, **hp)
    v = P["val"]
    m = YOLO(str(best)).val(data=a.data, imgsz=v["imgsz"], batch=v["batch"], conf=v["conf"], iou=v["iou"],
                            split=v["split"], plots=False, project=str(OUT / "runs"), name=name + "_val")
    out = {"model": a.model, "seed": seed, "train_hp": hp, "val": v, "train_wall_s": time.time() - t0,
           "protocol_sha256": hashlib.sha256(Path(a.protocol).read_bytes()).hexdigest(),
           "best_pt": {"path": str(best), "sha256": hashlib.sha256(best.read_bytes()).hexdigest()},
           "mAP50": float(m.box.map50), "mAP50_95": float(m.box.map),
           "per_class_mAP50_95": {m.names[i]: float(x) for i, x in enumerate(m.box.maps)},
           "note": "extra-seed run for mean+-std (C3); not a protocol result (protocol locks seed 17)"}
    res.write_text(json.dumps(out, indent=1)); print("RESULT", name, out["mAP50_95"])
