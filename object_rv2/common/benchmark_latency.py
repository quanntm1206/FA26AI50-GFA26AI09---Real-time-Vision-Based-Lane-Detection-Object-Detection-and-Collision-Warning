"""Fair latency benchmark: run on ONE common machine for all collected best.pt files.

Usage:
  python benchmark_latency.py --results <collected>\\results_all --data <...>\\bdd100k_det_yolo\\data.yaml --out latency.json
Measures end-to-end Ultralytics predict time (preprocess + inference + postprocess) at imgsz 640, batch 1,
FP16 on GPU, over N fixed val images after warmup. Order of models is randomised per round to avoid
thermal bias; reports p50/p95/mean per stage.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path


def pct(values: list[float], q: float) -> float:
    s = sorted(values)
    k = (len(s) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def summarize(samples: list[dict]) -> dict:
    out = {}
    for stage in ("preprocess", "inference", "postprocess", "total"):
        vals = [s[stage] for s in samples]
        out[stage] = {"p50": round(pct(vals, 0.5), 3), "p95": round(pct(vals, 0.95), 3), "mean": round(statistics.fmean(vals), 3)}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, required=True, help="folder containing result_*.json from all machines")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--images", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--device", default="0")
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"refusing to overwrite {a.out}")

    import torch
    import yaml
    from ultralytics import YOLO

    data = yaml.safe_load(a.data.read_text(encoding="utf-8"))
    val_dir = Path(data["path"]) / data["val"]
    imgs = sorted(val_dir.glob("*.jpg"))[: a.images]
    results = sorted(p for p in a.results.rglob("result_*.json") if "_smoke" not in p.name)
    models = {}
    for r in results:
        j = json.loads(r.read_text(encoding="utf-8"))
        best = Path(j["best_pt"]["path"])
        if not best.is_file():
            best = r.parent / "runs" / j["run_name"] / "weights" / "best.pt"
        models[j["model"]] = YOLO(str(best))
    if not models:
        raise SystemExit("no result_*.json found")
    samples = {m: [] for m in models}
    half = torch.cuda.is_available()
    for m, model in models.items():
        for img in imgs[: a.warmup]:
            model.predict(str(img), imgsz=640, device=a.device, half=half, verbose=False)
    rng = random.Random(17)
    for _ in range(a.rounds):
        order = list(models)
        rng.shuffle(order)
        for m in order:
            for img in imgs:
                sp = models[m].predict(str(img), imgsz=640, device=a.device, half=half, verbose=False)[0].speed
                samples[m].append({**sp, "total": sum(sp.values())})
    env = {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "half": half}
    report = {"schema": "object-rv2-latency-v1", "environment": env, "images": len(imgs), "rounds": a.rounds,
              "models": {m: summarize(s) for m, s in samples.items()}}
    a.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["models"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
