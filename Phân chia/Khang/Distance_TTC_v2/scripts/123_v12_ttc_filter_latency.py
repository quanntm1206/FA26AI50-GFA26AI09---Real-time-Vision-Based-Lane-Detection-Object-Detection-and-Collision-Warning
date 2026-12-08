"""v12 report tables: CPU cost of the TTC filter step per object for T0 (box ratio), T1 (LS5), T2 (EKF-h) and the filter part of T3
(MultiCueEKF with one cue; the KLT scale cue itself is timed in the locked run, latency_ms_cpu_1thread.klt_per_object).
Synthetic approaching track (constant closing speed, 10 fps); numbers are timing only, not accuracy.

  /d/adas_work/.venv/Scripts/python.exe scripts/123_v12_ttc_filter_latency.py [--out results/v12/ttc_filter_latency.json]
"""

import argparse
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.config import PROJECT_DIR, load_config  # noqa: E402
from dtt.ttc_kf import ScaleEKF  # noqa: E402
from dtt.ttc_multi import MultiCueEKF, r_of_logtau  # noqa: E402
from dtt.v12.evalkit import WindowLSt  # noqa: E402

N_FRAMES = 200  # frames per synthetic track
N_REPEAT = 50  # tracks timed (after N_WARM)
N_WARM = 5
FPS = 10.0


def ekf_params(cfg):  # same as scripts/95_v11_ttc_depth.py::ekf_params
    return dict(
        cfg["v8"]["kf"],
        **json.loads((PROJECT_DIR / cfg["v8"]["protocol_ttc_kf"]).read_text())[
            "ekf_params"
        ],
    )


def track():
    t = np.arange(N_FRAMES) / FPS
    z = 40.0 - 8.0 * t  # 40 m, 8 m/s closing
    z = np.maximum(z, 2.0)
    h = 1.5 * 720.0 / z
    return t, h


def time_method(make, step):
    t, h = track()
    per = []
    for rep in range(N_WARM + N_REPEAT):
        st = make()
        t0 = time.perf_counter()
        for i in range(N_FRAMES):
            step(st, i, t, h)
        dt = (time.perf_counter() - t0) * 1e3 / N_FRAMES
        if rep >= N_WARM:
            per.append(dt)
    a = np.array(per)
    return {
        "mean_ms": float(a.mean()),
        "median_ms": float(np.median(a)),
        "p95_ms": float(np.percentile(a, 95)),
        "n_tracks": N_REPEAT,
        "frames_per_track": N_FRAMES,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out",
        default=str(PROJECT_DIR / "results" / "v12" / "ttc_filter_latency.json"),
    )
    a = ap.parse_args()
    cfg = load_config()
    p = ekf_params(cfg)

    def s_t0(st, i, t, h):
        if i:
            r_of_logtau(math.log(h[i - 1] / h[i]), 1, t[i] - t[i - 1])

    def s_t1(st, i, t, h):
        st.step(i, h[i], t[i])

    def s_t2(st, i, t, h):
        st.step(t[i], 1.0, h[i], 20.0, True)

    def s_t3(st, i, t, h):
        cues = ()
        if i:
            cues = ((1, math.log(h[i - 1] / h[i]), 0.01, t[i] - t[i - 1]),)
        st.step(t[i], 1.0, h[i], 20.0, True, cues)

    res = {
        "T0_box_ratio": time_method(lambda: None, s_t0),
        "T1_ls5": time_method(lambda: WindowLSt(5), s_t1),
        "T2_ekf_h": time_method(lambda: ScaleEKF(p), s_t2),
        "T3_filter_only": time_method(lambda: MultiCueEKF(p), s_t3),
        "note": "per object per frame, Python, 1 thread; T3 total = T3_filter_only + latency_ms_cpu_1thread.klt_per_object of the locked run",
        "machine": platform.processor() or platform.machine(),
        "python": platform.python_version(),
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(
        json.dumps(
            {k: v["mean_ms"] for k, v in res.items() if isinstance(v, dict)}, indent=1
        )
    )


if __name__ == "__main__":
    main()
