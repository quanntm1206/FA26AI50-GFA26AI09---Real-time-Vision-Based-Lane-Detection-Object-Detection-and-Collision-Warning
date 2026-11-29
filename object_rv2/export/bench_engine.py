"""W4: detector-only latency of a model file (.pt / .onnx / TensorRT .engine) through Ultralytics predict, batch 1, on real
frames (KITTI Tracking image_02, cycled), 50 warm-up + N timed frames. Reports p50/p95/mean of Ultralytics' per-stage times
(preprocess / inference / postprocess, ms) and the GPU name. Run with the GPU otherwise idle (pre-registered latency guard).
  python bench_engine.py --model d1_960_fp16.engine --imgsz 960 [--half] --out bench_d1_960_fp16.json [--n 500]"""
import argparse, hashlib, json
from datetime import datetime, timezone
from pathlib import Path

K = Path("/mnt/e/Đồ án/data/canonical/KITTI/Tracking/training/image_02")


def pct(v, q):
    s = sorted(v)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--imgsz", type=int, required=True)
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    import torch
    from ultralytics import YOLO

    frames = sorted(K.glob("*/*.png"))[:: 7][: a.n + a.warmup]
    model = YOLO(str(a.model), task="detect")
    times = {"preprocess": [], "inference": [], "postprocess": []}
    for i, f in enumerate(frames):
        r = model.predict(str(f), imgsz=a.imgsz, half=a.half, conf=0.25, verbose=False, device=0)[0]
        if i >= a.warmup:
            for k in times:
                times[k].append(float(r.speed[k]))
    h = hashlib.sha256(a.model.read_bytes()).hexdigest()
    out = {"model": str(a.model), "sha256": h, "imgsz": a.imgsz, "half": a.half, "n": len(times["inference"]),
           "gpu": torch.cuda.get_device_name(0), "created_utc": datetime.now(timezone.utc).isoformat(),
           **{k: {"p50": pct(v, 0.5), "p95": pct(v, 0.95), "mean": sum(v) / len(v)} for k, v in times.items()}}
    tot = [sum(x) for x in zip(*times.values())]
    out["total"] = {"p50": pct(tot, 0.5), "p95": pct(tot, 0.95), "mean": sum(tot) / len(tot)}
    a.out.parent.mkdir(parents=True, exist_ok=True); a.out.write_text(json.dumps(out, indent=1))
    print(a.model.name, a.imgsz, "inference p50 %.2f p95 %.2f | total p95 %.2f ms" %
          (out["inference"]["p50"], out["inference"]["p95"], out["total"]["p95"]))


if __name__ == "__main__":
    main()
