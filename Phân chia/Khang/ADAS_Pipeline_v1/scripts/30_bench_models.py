"""Task 3 / 1.5 — before/after optimisation benchmark: latency, memory, accuracy per model variant.

  python scripts/30_bench_models.py                    # all configs, each in its OWN subprocess
  python scripts/30_bench_models.py --only d1_pt_fp32 d1_ort_cuda_960
  python scripts/30_bench_models.py --list

What is timed (identical for every config): one model forward on an already pre-processed real KITTI frame
(letterbox / crop / resize happen OUTSIDE the timer). Host->device copy, forward, device->host copy of the raw
output tensor are INSIDE the timer (torch: with cuda.synchronize). No NMS / tracking. 50 warm-up + 300 timed runs
(config latency.*). Frames: KITTI Tracking (config paths.kitti_tracking), sequences in order, from 0000.
Memory: peak RSS (psutil, 10 ms sampler thread) and VRAM (pynvml: per-PID used memory when the driver reports it,
plus device-level delta over the pre-load baseline; torch.cuda.max_memory_allocated for torch configs).
Accuracy is NOT recomputed: it is joined from existing result JSON (path + key kept in the output).
Writes outputs/<utc>_bench_models/bench_models.json + bench_models.md.
"""

import argparse
import datetime
import json
import os
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))

MB = 1024 * 1024
BUSY_UTIL_PCT = 15  # idle desktop sits at ~5 %; above this another GPU job is assumed
MAX_RERUNS = 2

# ---- config table (data-driven; paths resolved from config.yaml / existing result folders) --------------------
# kind: d1 (img 1x3xHxW), clrnet (1x3x320x800 crop), oxm (two 1x3x128x128 crops)
# accuracy: list of (label, json path relative to repo (or absolute), key path inside the json, note)
VARIANTS = "outputs/20261029T160345Z_det_variants/variants.json"
QUANT = "outputs/20261029T100055Z_quant_d1/quant.json"
LANE = "outputs/20261029T160550Z_lane_variant/lane_variant.json"
OXM_DIR = "{dtt_repo}/outputs/20261110T123018Z_ttcnet_export"


def config_table(cfg):
    m = cfg["models"]
    oxm = OXM_DIR.format(dtt_repo=cfg["paths"]["dtt_repo"])
    mat = cfg["paths"]["material"]
    BN = os.environ.get("BENCH_MODELS") or (Path(mat).parent / "bench_models").as_posix()  # Quân/Khang scratch ONNX variants
    return [
        dict(
            id="d1_pt_fp32",
            model="D1 YOLOv8s",
            kind="d1",
            runtime="pytorch",
            precision="fp32",
            device="cuda",
            path=m["detector_pt"],
            hw=[960, 960],
            accuracy=[
                (
                    "mAP50_7c, 2000 val, pt_960 (precision of that eval not recorded)",
                    QUANT,
                    "models.pt_960.mAP50_7c",
                )
            ],
        ),
        dict(
            id="d1_pt_fp16",
            model="D1 YOLOv8s",
            kind="d1",
            runtime="pytorch",
            precision="fp16",
            device="cuda",
            path=m["detector_pt"],
            hw=[960, 960],
            accuracy=[
                (
                    "mAP50_7c, 2000 val, pt_960 (same eval as fp32 row; fp16 not re-evaluated)",
                    QUANT,
                    "models.pt_960.mAP50_7c",
                )
            ],
        ),
        dict(
            id="d1_ort_cuda_960_fp32",
            model="D1 YOLOv8s",
            kind="d1",
            runtime="onnxruntime",
            precision="fp32",
            device="cuda",
            path=m["detector_onnx"],
            hw=[960, 960],
            accuracy=[
                ("mAP50_7c, 10k BDD val", VARIANTS, "variants.960x960_fp32.mAP50_7c")
            ],
        ),
        dict(
            id="d1_ort_cpu_960x544_fp32",
            model="D1 YOLOv8s",
            kind="d1",
            runtime="onnxruntime",
            precision="fp32",
            device="cpu",
            path=f"{BN}/d1_960x544.onnx",
            hw=[544, 960],
            extra=True,
            accuracy=[
                ("mAP50_7c, 10k BDD val", VARIANTS, "variants.960x544_fp32.mAP50_7c")
            ],
        ),
        dict(
            id="d1_ort_cpu_960x544_int8",
            model="D1 YOLOv8s",
            kind="d1",
            runtime="onnxruntime",
            precision="int8",
            device="cpu",
            path=f"{BN}/d1_960x544_int8.onnx",
            hw=[544, 960],
            accuracy=[
                ("mAP50_7c, 10k BDD val", VARIANTS, "variants.960x544_int8.mAP50_7c")
            ],
        ),
        dict(
            id="d1_ort_cpu_640_fp32",
            model="D1 YOLOv8s",
            kind="d1",
            runtime="onnxruntime",
            precision="fp32",
            device="cpu",
            path=f"{BN}/d1_640.onnx",
            hw=[640, 640],
            extra=True,
            accuracy=[("mAP50_7c, 2000 val", QUANT, "models.onnx_fp32_640.mAP50_7c")],
        ),
        dict(
            id="d1_ort_cpu_640_int8",
            model="D1 YOLOv8s",
            kind="d1",
            runtime="onnxruntime",
            precision="int8",
            device="cpu",
            path=f"{BN}/d1_640_int8.onnx",
            hw=[640, 640],
            accuracy=[
                ("mAP50_7c, 2000 val", QUANT, "models.onnx_int8_640.mAP50_7c"),
                ("mAP50_7c, 10k BDD val", VARIANTS, "variants.d1_640_int8.mAP50_7c"),
            ],
        ),
        dict(
            id="clrnet_ort_cuda_fp32",
            model="CLRNet-R18",
            kind="clrnet",
            runtime="onnxruntime",
            precision="fp32",
            device="cuda",
            path=m["clrnet_onnx"],
            hw=[320, 800],
            accuracy=[
                (
                    "reference model of the lane variant gate (no own accuracy; variants are scored vs it)",
                    LANE,
                    "ref_sha256",
                )
            ],
        ),
        dict(
            id="clrnet_ort_cpu_fp32",
            model="CLRNet-R18",
            kind="clrnet",
            runtime="onnxruntime",
            precision="fp32",
            device="cpu",
            path=m["clrnet_onnx"],
            hw=[320, 800],
            extra=True,
            accuracy=[("same weights as CUDA row", LANE, "ref_sha256")],
        ),
        dict(
            id="clrnet_ort_cpu_int8_bn",
            model="CLRNet-R18 (int8 backbone+neck, full graph)",
            kind="clrnet",
            runtime="onnxruntime",
            precision="int8",
            device="cpu",
            partial=True,
            path=f"{mat}/models/clrnet-r18.int8.backbone_neck.onnx",
            hw=[320, 800],
            accuracy=[
                ("ego_px_median_1920 vs fp32 ref (px)", LANE, "ego_px_median_1920"),
                ("ego_px_p95_1920 vs fp32 ref (px)", LANE, "ego_px_p95_1920"),
                ("marking_agreement vs fp32 ref", LANE, "marking_agreement"),
                ("gate_lane_pass", LANE, "gate_lane_pass"),
            ],
        ),
        dict(
            id="oxm_ort_cpu_fp32",
            model="OX-M TTCNet",
            kind="oxm",
            runtime="onnxruntime",
            precision="fp32",
            device="cpu",
            path=f"{oxm}/oxm_fp32.onnx",
            hw=[128, 128],
            accuracy=[
                (
                    "holdout_mid (metric from oxm_meta.json)",
                    f"{oxm}/oxm_meta.json",
                    "holdout_mid.fp32",
                )
            ],
        ),
        dict(
            id="oxm_ort_cpu_int8",
            model="OX-M TTCNet",
            kind="oxm",
            runtime="onnxruntime",
            precision="int8",
            device="cpu",
            path=f"{oxm}/oxm_int8.onnx",
            hw=[128, 128],
            accuracy=[
                (
                    "holdout_mid (metric from oxm_meta.json)",
                    f"{oxm}/oxm_meta.json",
                    "holdout_mid.int8",
                )
            ],
        ),
    ]


# ---- pure helpers (unit-tested) ---------------------------------------------------------------------------------
def summarize_ms(ms):
    """p50/p95/mean/min/max of per-run latencies (ms) + FPS from p50 and from mean."""
    import numpy as np

    v = np.asarray(ms, float)
    if v.size == 0:
        raise ValueError("no timings")
    p50, mean = float(np.percentile(v, 50)), float(v.mean())
    return {
        "n": int(v.size),
        "p50_ms": p50,
        "p95_ms": float(np.percentile(v, 95)),
        "mean_ms": mean,
        "min_ms": float(v.min()),
        "max_ms": float(v.max()),
        "fps_p50": 1000.0 / p50,
        "fps_mean": 1000.0 / mean,
    }


def get_key(obj, dotted):
    """'a.b.c' -> obj['a']['b']['c'] (KeyError names the missing part)."""
    cur = obj
    for part in dotted.split("."):
        cur = cur[part]
    return cur


def join_accuracy(entries, repo=HERE):
    """[(label, json path, key, ) ...] -> [{label, file, key, value}]; value None + error when the file/key is missing."""
    out = []
    for label, path, key in entries:
        p = Path(path) if Path(path).is_absolute() else repo / path
        rec = {"label": label, "file": str(path).replace("\\", "/"), "key": key}
        try:
            rec["value"] = get_key(json.loads(p.read_text(encoding="utf-8")), key)
        except (OSError, KeyError, ValueError) as e:
            rec["value"], rec["error"] = None, f"{type(e).__name__}: {e}"
        out.append(rec)
    return out


def delta(before, after):
    """absolute and percent change after vs before (percent of before); None when undefined."""
    if before is None or after is None:
        return {"abs": None, "pct": None}
    return {
        "abs": after - before,
        "pct": None if before == 0 else 100.0 * (after - before) / abs(before),
    }


def peak_tracker_summary(samples_bytes):
    return {
        "peak_rss_mb": max(samples_bytes) / MB if samples_bytes else None,
        "n_samples": len(samples_bytes),
    }


def _fmt(x, nd=1):
    return "–" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def render_markdown(res):
    rows = res["configs"]
    lines = [
        f"# Model benchmark {res['_meta']['utc']}",
        "",
        f"GPU: {res['_meta']['hardware']['gpu']} · CPU: {res['_meta']['hardware']['cpu']} · "
        f"torch {res['_meta']['versions']['torch']} · ORT {res['_meta']['versions']['onnxruntime']} · "
        f"{res['_meta']['warmup']} warm-up + {res['_meta']['n']} timed per config, each config in its own process.",
        "",
        "| config | provider used | size MB | p50 ms | p95 ms | FPS (p50) | peak RSS MB | peak VRAM MB (PID / device Δ / torch alloc) | accuracy (source key) |",
        "|---|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in rows:
        if r.get("error"):
            lines.append(f"| {r['id']} | FAILED: {r['error'][:80]} | | | | | | | |")
            continue
        t, mem = r["timing"], r["memory"]
        vr = " / ".join(
            _fmt(mem.get(k))
            for k in (
                "vram_pid_peak_mb",
                "vram_device_delta_peak_mb",
                "torch_max_allocated_mb",
            )
        )
        acc = "<br>".join(
            f"{a['label']}: {_fmt(a['value'], 4)} (`{Path(a['file']).name}:{a['key']}`)"
            for a in r["accuracy"]
        )
        lines.append(
            f"| {r['id']} | {r['provider_used']} | {r['model_file_mb']:.1f} | {t['p50_ms']:.2f} | {t['p95_ms']:.2f} | "
            f"{t['fps_p50']:.1f} | {_fmt(mem['peak_rss_mb'])} | {vr} | {acc} |"
        )
    if res.get("deltas"):
        lines += [
            "",
            "## Before → after",
            "",
            "| pair | metric | before | after | abs Δ | % Δ |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for d in res["deltas"]:
            lines.append(
                f"| {d['before']} → {d['after']} | {d['metric']} | {_fmt(d['before_value'], 3)} | {_fmt(d['after_value'], 3)} | "
                f"{_fmt(d['abs'], 3)} | {_fmt(d['pct'])} % |"
            )
    lines += [
        "",
        "Accuracy is joined from existing JSON (not recomputed); the evaluation sets differ between rows (see label): "
        "only compare accuracy within the same set. VRAM per-PID may be null on Windows/WDDM (driver reports N/A); "
        "device Δ is the whole-GPU used memory minus the pre-load baseline (GPU otherwise idle).",
    ]
    return "\n".join(lines) + "\n"


PAIRS = [  # (before id, after id)
    ("d1_pt_fp32", "d1_pt_fp16"),
    ("d1_pt_fp32", "d1_ort_cuda_960_fp32"),
    ("d1_ort_cpu_960x544_fp32", "d1_ort_cpu_960x544_int8"),
    ("d1_ort_cpu_640_fp32", "d1_ort_cpu_640_int8"),
    ("clrnet_ort_cpu_fp32", "clrnet_ort_cpu_int8_bn"),
    ("oxm_ort_cpu_fp32", "oxm_ort_cpu_int8"),
]


def build_deltas(by_id):
    out = []
    for b, a in PAIRS:
        rb, ra = by_id.get(b), by_id.get(a)
        if not rb or not ra or rb.get("error") or ra.get("error"):
            continue
        mets = [
            ("p50_ms", rb["timing"]["p50_ms"], ra["timing"]["p50_ms"]),
            ("fps_p50", rb["timing"]["fps_p50"], ra["timing"]["fps_p50"]),
            ("model_file_mb", rb["model_file_mb"], ra["model_file_mb"]),
            ("peak_rss_mb", rb["memory"]["peak_rss_mb"], ra["memory"]["peak_rss_mb"]),
            (
                "vram_device_delta_peak_mb",
                rb["memory"].get("vram_device_delta_peak_mb"),
                ra["memory"].get("vram_device_delta_peak_mb"),
            ),
        ]
        for xb in rb["accuracy"]:
            for xa in ra["accuracy"]:
                same_set = xb["file"] == xa["file"] and xb["label"].split(" (")[0] == xa["label"].split(" (")[0]
                if same_set and xb["key"] != xa["key"] and isinstance(xb["value"], float) and isinstance(xa["value"], float):
                    mets.append((f"accuracy {xa['label']}", xb["value"], xa["value"]))
        for name, vb, va_ in mets:
            out.append(
                {
                    "before": b,
                    "after": a,
                    "metric": name,
                    "before_value": vb,
                    "after_value": va_,
                    **delta(vb, va_),
                }
            )
    return out


# ---- worker (one config, own process) ---------------------------------------------------------------------------
def kitti_frame_paths(cfg, need):
    root = Path(cfg["paths"]["kitti_tracking"]) / "image_02"
    files = []
    for seq in sorted(p for p in root.iterdir() if p.is_dir()):
        files += sorted(seq.glob("*.png"))
        if len(files) >= need:
            break
    return files[:need]


def letterbox(bgr, hw, cv2, np):
    h, w = hw
    r = min(h / bgr.shape[0], w / bgr.shape[1])
    nh, nw = round(bgr.shape[0] * r), round(bgr.shape[1] * r)
    im = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    out = np.full((h, w, 3), 114, np.uint8)
    top, left = (h - nh) // 2, (w - nw) // 2
    out[top : top + nh, left : left + nw] = im
    return out


def make_input(kind, hw, bgr, nxt, cv2, np):
    """Pre-processed model input(s) (float32 NCHW, RGB 0..1), built OUTSIDE the timer."""

    def chw(x):
        return np.ascontiguousarray(
            x[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        )

    if kind == "d1":
        return [chw(letterbox(bgr, hw, cv2, np))]
    if kind == "clrnet":  # crop top 17 % as on the phone, resize to 800x320
        top = int(bgr.shape[0] * 0.17)
        return [
            chw(cv2.resize(bgr[top:], (hw[1], hw[0]), interpolation=cv2.INTER_LINEAR))
        ]

    def crop(f):
        h, w = f.shape[:2]
        y, x = h // 2 - hw[0] // 2, w // 2 - hw[1] // 2
        return chw(f[y : y + hw[0], x : x + hw[1]])

    return [crop(bgr), crop(nxt)]


def worker(cid, out_json):
    import cv2
    import numpy as np
    import psutil

    from adas.config import load_config

    cfg = load_config()
    spec = next(c for c in config_table(cfg) if c["id"] == cid)
    warm, n = cfg["latency"]["warmup"], cfg["latency"]["n_frames"]
    files = kitti_frame_paths(cfg, warm + n + 1)
    if len(files) < warm + n + 1:
        raise SystemExit(f"only {len(files)} KITTI frames found")
    proc = psutil.Process()
    peak = {"rss": proc.memory_info().rss, "stop": False}

    def sampler():
        while not peak["stop"]:
            peak["rss"] = max(peak["rss"], proc.memory_info().rss)
            time.sleep(0.01)

    nv = None
    try:
        import pynvml

        pynvml.nvmlInit()
        nv = (pynvml, pynvml.nvmlDeviceGetHandleByIndex(0))
    except Exception:  # noqa: BLE001
        pass

    def vram():
        """(per-PID used MB or None, device used MB or None)"""
        if not nv:
            return None, None
        pm, h = nv
        dev = pm.nvmlDeviceGetMemoryInfo(h).used / MB
        pid = None
        for fn in (
            "nvmlDeviceGetComputeRunningProcesses",
            "nvmlDeviceGetGraphicsRunningProcesses",
        ):
            try:
                for p in getattr(pm, fn)(h):
                    if p.pid == os.getpid() and p.usedGpuMemory is not None:
                        pid = max(pid or 0, p.usedGpuMemory / MB)
            except Exception:  # noqa: BLE001
                pass
        return pid, dev

    rss_import = proc.memory_info().rss
    _, dev_base = vram()
    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    rec = {
        "id": cid,
        "model": spec["model"],
        "runtime": spec["runtime"],
        "precision": spec["precision"],
        "device_requested": spec["device"],
        "model_path": str(spec["path"]).replace("\\", "/"),
        "input_hw": spec["hw"],
        "partial_model": bool(spec.get("partial")),
        "model_file_mb": Path(spec["path"]).stat().st_size / MB,
    }
    vram_pid_peak, vram_dev_peak = [], []

    def poll():
        a, b = vram()
        if a is not None:
            vram_pid_peak.append(a)
        if b is not None:
            vram_dev_peak.append(b)

    torch_alloc = None
    if spec["runtime"] == "pytorch":
        import torch
        from ultralytics import YOLO

        net = YOLO(str(spec["path"]), task="detect").model.cuda().eval()
        half = spec["precision"] == "fp16"
        net = net.half() if half else net.float()
        torch.cuda.reset_peak_memory_stats()
        rec["provider_used"] = (
            f"torch {torch.__version__} cuda:0 {'fp16' if half else 'fp32'}"
        )

        def run(inp):
            x = torch.from_numpy(inp[0]).cuda()
            x = x.half() if half else x
            with torch.inference_mode():
                y = net(x)
            y = y[0] if isinstance(y, (list, tuple)) else y
            torch.cuda.synchronize()
            return y.float().cpu().numpy()
    else:
        import onnxruntime as ort

        from adas.lane import ort_providers

        want = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if spec["device"] == "cuda"
            else ["CPUExecutionProvider"]
        )
        sess = ort.InferenceSession(str(spec["path"]), providers=ort_providers(want))
        used = sess.get_providers()
        rec["provider_used"] = used[0]
        rec["providers_all"] = used
        if spec["device"] == "cuda" and used[0] != "CUDAExecutionProvider":
            raise SystemExit(f"CUDA EP requested but session uses {used}")
        names = [i.name for i in sess.get_inputs()]

        def run(inp):
            return sess.run(None, dict(zip(names, inp)))

    def prep(i):
        f = cv2.imread(str(files[i]))
        nx = cv2.imread(str(files[i + 1])) if spec["kind"] == "oxm" else None
        return make_input(spec["kind"], spec["hw"], f, nx, cv2, np)

    for i in range(warm):
        run(prep(i))
    poll()
    ms = []
    for i in range(warm, warm + n):
        inp = prep(i)
        t0 = time.perf_counter()
        run(inp)
        ms.append((time.perf_counter() - t0) * 1000.0)
        if i % 10 == 0:
            poll()
    poll()
    peak["stop"] = True
    th.join()
    if spec["runtime"] == "pytorch":
        import torch

        torch_alloc = torch.cuda.max_memory_allocated() / MB
    rec["timing"] = summarize_ms(ms)
    rec["memory"] = {
        "peak_rss_mb": peak["rss"] / MB,
        "rss_after_imports_mb": rss_import / MB,
        "vram_pid_peak_mb": max(vram_pid_peak) if vram_pid_peak else None,
        "vram_device_baseline_mb": dev_base,
        "vram_device_delta_peak_mb": (max(vram_dev_peak) - dev_base)
        if vram_dev_peak and dev_base is not None
        else None,
        "torch_max_allocated_mb": torch_alloc,
    }
    rec["frames"] = {
        "first": str(files[0]).replace("\\", "/"),
        "n_warmup": warm,
        "n_timed": n,
    }
    Path(out_json).write_text(json.dumps(rec, indent=2), encoding="utf-8")


# ---- orchestrator -----------------------------------------------------------------------------------------------
def gpu_activity(samples=5, gap_s=0.2):
    """Other-GPU-activity check recorded around every timed run: nvidia-smi compute apps (name, pid, MiB; the Windows
    desktop shows many [N/A] entries) + NVML utilisation samples. `busy` = mean util > BUSY_UTIL_PCT or a python/CUDA app
    other than this process holds memory (then the run is flagged for re-run)."""
    import os as _os
    import subprocess as _sp
    import time as _t

    out = {"apps": [], "util_samples": []}
    try:
        r = _sp.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
                    capture_output=True, text=True, timeout=20)
        for ln in r.stdout.strip().splitlines():
            pid, name, mem = [x.strip() for x in ln.split(",", 2)]
            out["apps"].append({"pid": int(pid), "name": name.replace("\\", "/").rsplit("/", 1)[-1], "used": mem})
    except Exception as e:  # noqa: BLE001
        out["nvidia_smi_error"] = str(e)
    try:
        import pynvml

        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        for _ in range(samples):
            out["util_samples"].append(pynvml.nvmlDeviceGetUtilizationRates(h).gpu)
            _t.sleep(gap_s)
    except Exception as e:  # noqa: BLE001
        out["nvml_error"] = str(e)
    mean = sum(out["util_samples"]) / len(out["util_samples"]) if out["util_samples"] else None
    other = [a for a in out["apps"] if a["pid"] != _os.getpid() and a["name"].lower().startswith(("python", "pythonw"))
             and a["used"] not in ("[N/A]", "0 MiB")]
    out["util_mean"], out["other_cuda_python_apps"] = mean, other
    out["busy"] = bool(other) or (mean is not None and mean > BUSY_UTIL_PCT)
    return out


def hardware_info():
    import psutil
    import torch

    info = {
        "gpu": torch.cuda.get_device_name(0),
        "cpu": platform.processor(),
        "cpu_logical": psutil.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "os": platform.platform(),
    }
    try:
        import pynvml

        pynvml.nvmlInit()
        d = pynvml.nvmlSystemGetDriverVersion()
        info["nvidia_driver"] = d.decode() if isinstance(d, bytes) else d
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        info["gpu_total_mb"] = pynvml.nvmlDeviceGetMemoryInfo(h).total / MB
        info["gpu_util_pct_at_start"] = pynvml.nvmlDeviceGetUtilizationRates(h).gpu
        info["gpu_used_mb_at_start"] = pynvml.nvmlDeviceGetMemoryInfo(h).used / MB
    except Exception as e:  # noqa: BLE001
        info["nvml_error"] = str(e)
    return info


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--worker")
    ap.add_argument("--out-json")
    args = ap.parse_args()
    from adas.config import add_import_paths, config_sha256, load_config

    if args.worker:
        add_import_paths(load_config())
        return worker(args.worker, args.out_json)
    cfg = load_config()
    table = config_table(cfg)
    if args.list:
        for c in table:
            print(c["id"], c["path"])
        return
    import onnxruntime
    import torch

    utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(cfg["paths"]["outputs"]) / f"{utc}_bench_models"
    out.mkdir(parents=True)
    rows = []
    for c in table:
        if args.only and c["id"] not in args.only:
            continue
        tmp = out / f"_{c['id']}.json"
        print(f"== {c['id']}", flush=True)
        attempts = []
        for attempt in range(1 + MAX_RERUNS):
            pre = gpu_activity()
            tmp.unlink(missing_ok=True)
            r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", c["id"], "--out-json", str(tmp)],
                               capture_output=True, text=True)
            post = gpu_activity()
            attempts.append({"gpu_before": pre, "gpu_after": post, "overlap_suspected": pre["busy"] or post["busy"]})
            if not (pre["busy"] or post["busy"]) or c["device"] == "cpu" and not (pre["other_cuda_python_apps"] or post["other_cuda_python_apps"]):
                break  # clean (a CPU-only config tolerates desktop GPU load)
            print(f"  other GPU activity (util {pre['util_mean']}/{post['util_mean']}) -> re-run", flush=True)
            time.sleep(15)
        if r.returncode != 0 or not tmp.exists():
            rec = {"id": c["id"], "error": (r.stderr.strip().splitlines() or ["worker failed"])[-1], "stderr_tail": r.stderr[-1500:]}
            print("  FAILED", rec["error"], flush=True)
        else:
            rec = json.loads(tmp.read_text(encoding="utf-8"))
            tmp.unlink()
            print(f"  {rec['provider_used']}  p50={rec['timing']['p50_ms']:.2f} ms  rss={rec['memory']['peak_rss_mb']:.0f} MB", flush=True)
        rec["gpu_activity_attempts"] = attempts
        rec["overlap_suspected"] = attempts[-1]["overlap_suspected"]
        rec["accuracy"] = join_accuracy(c["accuracy"])
        rec["extra_baseline_row"] = bool(c.get("extra"))
        rows.append(rec)
        time.sleep(2)  # let the driver release VRAM before the next baseline
    res = {
        "configs": rows,
        "deltas": build_deltas({r["id"]: r for r in rows}),
        "_meta": {
            "argv": sys.argv,
            "utc": utc,
            "config_sha256": config_sha256(),
            "hardware": hardware_info(),
            "versions": {
                "torch": torch.__version__,
                "onnxruntime": onnxruntime.__version__,
                "python": platform.python_version(),
                "ultralytics": __import__("ultralytics").__version__,
            },
            "warmup": cfg["latency"]["warmup"],
            "n": cfg["latency"]["n_frames"],
            "timed_region": "H2D + forward + D2H of raw output; pre-processing and NMS excluded",
            "source": "KITTI Tracking sequences in order from 0000",
        },
    }
    (out / "bench_models.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (out / "bench_models.md").write_text(render_markdown(res), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
