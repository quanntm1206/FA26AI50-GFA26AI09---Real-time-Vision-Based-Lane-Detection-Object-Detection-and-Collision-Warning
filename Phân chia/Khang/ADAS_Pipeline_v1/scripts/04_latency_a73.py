"""E3 (phone) — ONNX Runtime CPU latency of each pipeline model on the Galaxy A73, via adb.

  python scripts/04_latency_a73.py [--rounds 2] [--iters 100]

Installs android_bench (ORT Android 1.20.0, same as the team's LaneTeach app), pushes the models into the app's
external files dir, runs them interleaved (round-robin, `rounds` times) so thermal drift hits every model alike,
and records thermal status (PowerManager) + battery temperature (dumpsys battery) around each run.
Only session.run() is timed: no camera, pre/post-processing or NMS.
"""

import argparse
import datetime
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
from adas.config import file_sha256, load_config  # noqa: E402

PKG = "vn.fa26.ortbench"
REMOTE = f"/sdcard/Android/data/{PKG}/files"
APK = (
    HERE
    / "android_bench"
    / "app"
    / "build"
    / "outputs"
    / "apk"
    / "release"
    / "app-release.apk"
)
ADB = os.environ.get("ADB") or str(
    Path(os.environ.get("LOCALAPPDATA", ""))
    / "Android"
    / "Sdk"
    / "platform-tools"
    / "adb.exe"
)
ENV = {**os.environ, "MSYS_NO_PATHCONV": "1"}
POLL_S = 2.0


def adb(*args, check=True):
    r = subprocess.run([ADB, *args], capture_output=True, text=True, env=ENV)
    if check and r.returncode != 0:
        raise RuntimeError(f"adb {' '.join(args)}: {r.stderr.strip()}")
    return r.stdout


def battery_c():
    m = re.search(r"temperature:\s*(\d+)", adb("shell", "dumpsys", "battery"))
    return int(m.group(1)) / 10.0 if m else None


def models(cfg, extra_dir):
    m = cfg["models"]
    mat = Path(cfg["paths"]["material"]) / "models"
    out = [
        ("clrnet_fp32", Path(m["clrnet_onnx"])),
        ("clrnet_int8", mat / "clrnet-r18.int8.backbone_neck.onnx"),
        ("c16_marking", Path(m["marking_onnx"])),
        ("d1_960", mat / "object" / "d1_rfs_960.onnx"),
    ]
    d640 = Path(extra_dir) / "d1_640.onnx"
    if d640.exists():
        out.append(("d1_640", d640))
    return out


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument(
        "--extra-models",
        default=os.environ.get("ADAS_BENCH_MODELS"), help="dir with extra models (d1_640.onnx); default <material>/../bench_models",
    )
    ap.add_argument("--timeout-s", type=int, default=1800)
    args = ap.parse_args()
    cfg = load_config()

    dev = adb("shell", "getprop", "ro.product.model").strip()
    adb("install", "-r", str(APK))
    adb(
        "shell",
        "am",
        "start",
        "-W",
        "-n",
        f"{PKG}/.MainActivity",
        "--es",
        "model",
        "none",
        "--es",
        "tag",
        "init",
    )
    time.sleep(POLL_S)  # creates the external files dir
    ms = models(cfg, args.extra_models or Path(cfg["paths"]["material"]).parent / "bench_models")
    for _, p in ms:
        adb("push", str(p), f"{REMOTE}/{p.name}")

    runs = []
    for rnd in range(args.rounds):
        for tag, p in ms:
            run_tag = f"{tag}_r{rnd + 1}"
            adb("shell", "rm", "-f", f"{REMOTE}/bench_{run_tag}.json")   # no stale result from an earlier run
            b0 = battery_c()
            adb(
                "shell",
                "am",
                "start",
                "-W",
                "-n",
                f"{PKG}/.MainActivity",
                "--es",
                "model",
                p.name,
                "--es",
                "tag",
                run_tag,
                "--ei",
                "warmup",
                str(args.warmup),
                "--ei",
                "iters",
                str(args.iters),
            )
            t0 = time.time()
            while time.time() - t0 < args.timeout_s:
                if (
                    adb("shell", "ls", f"{REMOTE}/bench_{run_tag}.json", check=False)
                    .strip()
                    .endswith(".json")
                ):
                    break
                time.sleep(POLL_S)
            time.sleep(POLL_S)
            res = json.loads(adb("shell", "cat", f"{REMOTE}/bench_{run_tag}.json"))
            res.update(
                model_key=tag,
                round=rnd + 1,
                battery_c_start=b0,
                battery_c_end=battery_c(),
                local_sha256=file_sha256(p),
            )
            res["sha_match"] = res.get("model_sha256") == res["local_sha256"]
            print(
                f"{run_tag}: p50 {res.get('p50_ms')} ms p95 {res.get('p95_ms')} thermal "
                f"{res.get('thermal_status_start')}->{res.get('thermal_status_end')} batt {b0}->{res['battery_c_end']}",
                flush=True,
            )
            runs.append(res)

    summary = {}
    for tag, _ in ms:
        r = [x for x in runs if x["model_key"] == tag and "ms" in x]
        allms = np.concatenate([np.array(x["ms"]) for x in r]) if r else np.array([])
        summary[tag] = {
            "p50_ms_per_round": [x["p50_ms"] for x in r],
            "p95_ms_per_round": [x["p95_ms"] for x in r],
            "p50_ms_pooled": float(np.percentile(allms, 50)) if len(allms) else None,
            "p95_ms_pooled": float(np.percentile(allms, 95)) if len(allms) else None,
            "max_thermal": max(x["thermal_status_end"] for x in r) if r else None,
            "sha_match": bool(r) and all(x["sha_match"] for x in r),
                        "n_ok_runs": len(r), "errors": [x.get("error") for x in runs if x["model_key"] == tag and "error" in x],
        }
    utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(cfg["paths"]["outputs"]) / f"{utc}_latency_a73"
    out.mkdir(parents=True)
    (out / "latency_a73.json").write_text(
        json.dumps(
            {
                "summary": summary,
                "runs": runs,
                "_meta": {
                    "argv": sys.argv,
                    "utc": utc,
                    "device": dev,
                    "ep": "CPU (ORT default threads)",
                    "ort": "1.20.0",
                    "timed": "session.run only, random input, batch 1",
                    "warmup": args.warmup,
                    "iters": args.iters,
                    "rounds": args.rounds,
                    "order": "round-robin over models",
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
