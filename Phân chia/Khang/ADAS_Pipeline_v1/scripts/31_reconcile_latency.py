"""Task 3 / 1.5 — reconcile the two PC end-to-end latency runs (e2e p50 18.5 ms vs 148.1 ms).

  python scripts/31_reconcile_latency.py            # re-runs scripts/03_latency_pc.py in 3 modes, same code path

Modes (each = one `03_latency_pc.py` subprocess, sequential + parallel, 50 warm-up + 300 frames, KITTI 0000...):
  plain          no flags                      (= outputs/20261028T131255Z_latency_pc)
  decode         --with-decode                 (isolates the cv2.imread cost)
  decode_fusion  --with-decode --fusion        (= results/20261106T151843Z_latency_pc)
Per-stage p50 (detect_track, lane, fusion, decode) of every run + the two historical JSONs are compared; the e2e gap
is decomposed per stage, the runtime meta (argv, ORT version, config sha) is diffed, and the lane/marking sessions'
actual providers and the GPU state are recorded. Writes outputs/<utc>_reconcile_latency/reconcile_latency.json.
Run with the GPU otherwise idle.
"""

import argparse
import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))

MODES = {
    "plain": [],
    "decode": ["--with-decode"],
    "decode_fusion": ["--with-decode", "--fusion"],
}
HISTORICAL = {
    "plain": "outputs/20261028T131255Z_latency_pc/latency.json",
    "decode_fusion": "results/20261106T151843Z_latency_pc/latency.json",
}
BUSY_UTIL_PCT = 15  # idle desktop ~5 %
MAX_RERUNS = 2
STAGES = ("detect_track", "lane", "fusion")


# ---- pure helpers (unit-tested) ---------------------------------------------------------------------------------
def stage_p50(run, mode="sequential"):
    """{stage: p50 ms} for one latency.json section (missing stages -> absent)."""
    sec = run[mode]
    return {k: v["p50"] for k, v in sec.items() if isinstance(v, dict) and "p50" in v}


def decompose_gap(slow, fast):
    """e2e p50 difference slow - fast, split into the named stages + a residual (overhead outside the timed stages).
    Returns {total_ms, ratio, stages: {stage: {fast, slow, delta_ms, share_pct}}, residual_ms}."""
    total = slow["e2e"] - fast["e2e"]
    out, acc = {}, 0.0
    for s in STAGES:
        if s in slow and s in fast:
            d = slow[s] - fast[s]
            acc += d
            out[s] = {
                "fast": fast[s],
                "slow": slow[s],
                "delta_ms": d,
                "share_pct": None if total == 0 else 100.0 * d / total,
            }
    return {
        "total_ms": total,
        "ratio": slow["e2e"] / fast["e2e"] if fast["e2e"] else None,
        "stages": out,
        "residual_ms": total - acc,
    }


def meta_diff(
    a,
    b,
    keys=(
        "argv",
        "config_sha256",
        "lane_runtime",
        "torch",
        "gpu",
        "with_decode",
        "fusion_fuc",
        "lane",
        "frame_size",
        "warmup",
        "n",
        "source",
        "detector",
    ),
):
    """Keys whose value differs between two `_meta` blocks (missing counts as None)."""
    return {k: {"a": a.get(k), "b": b.get(k)} for k in keys if a.get(k) != b.get(k)}


def dominant_stage(gap):
    st = gap["stages"]
    return max(st, key=lambda s: abs(st[s]["delta_ms"])) if st else None


def explain(gap, decode_p50, same_runtime):
    d = dominant_stage(gap)
    s = gap["stages"][d]
    txt = (
        f"e2e p50 differs by {gap['total_ms']:.1f} ms (x{gap['ratio']:.1f}); the largest part is `{d}` "
        f"({s['fast']:.1f} -> {s['slow']:.1f} ms, {s['share_pct']:.0f} % of the gap). "
        f"`decode` ({decode_p50:.1f} ms p50 with --with-decode) is a SEPARATE field and is not part of `e2e`, "
        f"so decoding cannot explain it."
    )
    if not same_runtime:
        txt += " The two runs also differ in runtime meta (see meta_diff)."
    return txt


def gpu_snapshot():
    try:
        import pynvml

        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        return {
            "util_pct": pynvml.nvmlDeviceGetUtilizationRates(h).gpu,
            "used_mb": pynvml.nvmlDeviceGetMemoryInfo(h).used / 2**20,
            "clock_sm_mhz": pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM),
            "power_w": pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0,
            "temp_c": pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU),
        }
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}


def gpu_activity(samples=5, gap_s=0.2):
    """Other-GPU-activity check recorded around every timed run: nvidia-smi compute apps (name, pid, MiB; the Windows
    desktop shows many [N/A] entries) + NVML utilisation samples. `busy` = mean util > BUSY_UTIL_PCT or a python/CUDA app
    other than this process holds memory (then the run is flagged for re-run)."""
    import os as _os
    import subprocess as _sp
    import time as _t

    out = {"apps": [], "util_samples": []}
    try:
        r = _sp.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=20,
        )
        for ln in r.stdout.strip().splitlines():
            pid, name, mem = [x.strip() for x in ln.split(",", 2)]
            out["apps"].append(
                {
                    "pid": int(pid),
                    "name": name.replace("\\", "/").rsplit("/", 1)[-1],
                    "used": mem,
                }
            )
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
    mean = (
        sum(out["util_samples"]) / len(out["util_samples"])
        if out["util_samples"]
        else None
    )
    other = [
        a
        for a in out["apps"]
        if a["pid"] != _os.getpid()
        and a["name"].lower().startswith(("python", "pythonw"))
        and a["used"] not in ("[N/A]", "0 MiB")
    ]
    out["util_mean"], out["other_cuda_python_apps"] = mean, other
    out["busy"] = bool(other) or (mean is not None and mean > BUSY_UTIL_PCT)
    return out


def lane_providers(cfg):
    """Providers the lane sessions actually get (CUDA EP silently falls back to CPU when DLLs are missing)."""
    import onnxruntime as ort

    from adas.lane import clrnet_session, ort_providers

    prov = ort_providers(cfg["lane"]["providers"])
    cl = clrnet_session(cfg["models"]["clrnet_onnx"], prov)
    mk = ort.InferenceSession(cfg["models"]["marking_onnx"], providers=prov)
    return {
        "requested": cfg["lane"]["providers"],
        "after_filter": prov,
        "clrnet": cl.get_providers(),
        "marking": mk.get_providers(),
        "ort": ort.__version__,
    }


def provider_evidence(prov, gap):
    cuda = [k for k in ("clrnet", "marking") if "CUDAExecutionProvider" in prov[k]]
    if cuda:
        return f"Lane sessions run on CUDA ({', '.join(cuda)}) in this environment (ORT {prov['ort']})."
    s = gap["stages"].get("lane")
    return (
        f"In this environment the lane sessions run on {prov['clrnet']} although CUDAExecutionProvider was requested "
        f"(ORT {prov['ort']}): CPU fallback. That reproduces the slow-lane signature"
        + (f" (hist lane {s['fast']:.1f} -> {s['slow']:.1f} ms)." if s else ".")
    )


def render_table(runs):
    """markdown: rows = run/mode, cols = stage p50."""
    cols = ("detect_track", "lane", "fusion", "e2e", "decode", "e2e_decode")
    lines = [
        "| run | pipeline | " + " | ".join(cols) + " |",
        "|---|---|" + "---:|" * len(cols),
    ]
    for name, run in runs.items():
        for mode in ("sequential", "parallel"):
            p = stage_p50(run, mode)
            lines.append(
                f"| {name} | {mode} | "
                + " | ".join(f"{p[c]:.1f}" if c in p else "–" for c in cols)
                + " |"
            )
    return "\n".join(lines)


# ---- main -------------------------------------------------------------------------------------------------------
def run_mode(cfg, name, flags):
    out_root = Path(cfg["paths"]["outputs"])
    cmd = [sys.executable, str(HERE / "scripts" / "03_latency_pc.py"), *flags]
    attempts = []
    for _ in range(1 + MAX_RERUNS):
        before = {p.name for p in out_root.glob("*_latency_pc")}
        pre = gpu_activity()
        r = subprocess.run(cmd, capture_output=True, text=True)
        post = gpu_activity()
        attempts.append(
            {
                "gpu_before": pre,
                "gpu_after": post,
                "overlap_suspected": pre["busy"] or post["busy"],
            }
        )
        if r.returncode != 0:
            raise SystemExit(f"{name}: 03_latency_pc failed: {r.stderr[-2000:]}")
        new = sorted({p.name for p in out_root.glob("*_latency_pc")} - before)
        if len(new) != 1:
            raise SystemExit(f"{name}: expected 1 new latency_pc folder, got {new}")
        if not attempts[-1]["overlap_suspected"]:
            break
        print(f"  other GPU activity -> re-run {name}", flush=True)
        time.sleep(15)
    js = out_root / new[0] / "latency.json"
    return json.loads(js.read_text(encoding="utf-8")), {
        "cmd": cmd[1:],
        "folder": f"outputs/{new[0]}",
        "gpu_activity_attempts": attempts,
        "overlap_suspected": attempts[-1]["overlap_suspected"],
        "stdout_tail": r.stdout.strip().splitlines()[-3:],
    }


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    ap.add_argument(
        "--broken-env",
        action="store_true",
        help="ADAS_NO_NVIDIA_DLL_FIX=1: reproduce the environment as found (CUDA EP fails to load -> CPU fallback)",
    )
    args = ap.parse_args()
    if args.broken_env:
        os.environ["ADAS_NO_NVIDIA_DLL_FIX"] = "1"
    from adas.config import add_import_paths, config_sha256, load_config

    cfg = load_config()
    add_import_paths(cfg)
    utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(cfg["paths"]["outputs"]) / f"{utc}_reconcile_latency"
    out.mkdir(parents=True)
    prov = lane_providers(cfg)
    print("lane providers:", prov, flush=True)
    new, info = {}, {}
    for name, flags in MODES.items():
        print(f"== {name} {flags}", flush=True)
        new[name], info[name] = run_mode(cfg, name, flags)
        print(
            " ",
            {
                m: {k: round(v, 1) for k, v in stage_p50(new[name], m).items()}
                for m in ("sequential", "parallel")
            },
            flush=True,
        )
    hist = {
        k: json.loads((HERE / p).read_text(encoding="utf-8"))
        for k, p in HISTORICAL.items()
    }
    gap_hist = decompose_gap(stage_p50(hist["decode_fusion"]), stage_p50(hist["plain"]))
    gap_now = decompose_gap(stage_p50(new["decode_fusion"]), stage_p50(new["plain"]))
    gap_fusion = decompose_gap(
        stage_p50(new["decode_fusion"]), stage_p50(new["decode"])
    )
    gap_decode = decompose_gap(stage_p50(new["decode"]), stage_p50(new["plain"]))
    gap_now_vs_hist_fast = decompose_gap(
        stage_p50(new["plain"]), stage_p50(hist["plain"])
    )
    dec = stage_p50(new["decode"])["decode"]
    res = {
        "runs_new": new,
        "runs_new_info": info,
        "runs_historical": {k: HISTORICAL[k] for k in hist},
        "lane_providers_now": prov,
        "gaps_sequential_p50": {
            "historical_148_vs_18.5": gap_hist,
            "now_decode_fusion_vs_plain": gap_now,
            "now_decode_vs_plain (decode flag only)": gap_decode,
            "now_decode_fusion_vs_decode (--fusion only)": gap_fusion,
            "now_plain_vs_historical_plain (drift)": gap_now_vs_hist_fast,
        },
        "meta_diff_historical_pair": meta_diff(
            hist["plain"]["_meta"], hist["decode_fusion"]["_meta"]
        ),
        "meta_diff_now_vs_historical_fast": meta_diff(
            hist["plain"]["_meta"], new["plain"]["_meta"]
        ),
        "explanation": {
            "historical_gap": explain(
                gap_hist,
                stage_p50(hist["decode_fusion"])["decode"],
                not meta_diff(
                    hist["plain"]["_meta"],
                    hist["decode_fusion"]["_meta"],
                    ("lane_runtime", "torch", "gpu"),
                ),
            ),
            "provider_evidence": provider_evidence(prov, gap_hist),
            "flags": f"Flags alone do not explain it: with the SAME environment, decode vs plain e2e p50 differ by "
            f"{gap_decode['total_ms']:.1f} ms and --fusion adds {gap_fusion['total_ms']:.1f} ms (fusion stage "
            f"{gap_fusion['stages']['fusion']['delta_ms']:.2f} ms).",
        },
        "table_md": render_table(
            {
                **{f"hist:{k}": v for k, v in hist.items()},
                **{f"now:{k}": v for k, v in new.items()},
            }
        ),
        "gpu_after": gpu_snapshot(),
        "_meta": {
            "broken_env_repro": bool(args.broken_env),
            "argv": sys.argv,
            "utc": utc,
            "config_sha256": config_sha256(),
        },
    }
    (out / "reconcile_latency.json").write_text(
        json.dumps(res, indent=2), encoding="utf-8"
    )
    (out / "reconcile_latency.md").write_text(
        res["table_md"] + "\n\n" + "\n\n".join(res["explanation"].values()) + "\n",
        encoding="utf-8",
    )
    print(res["table_md"])
    print(json.dumps(res["explanation"], indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
