"""Load-test ladder: one locust run per step, plus resource sampling. Thin wrappers: run_loadtest.sh / run_loadtest.ps1.

Config (CLI flag > env > default constant):
  --host / LOAD_HOST            frontend proxy base URL        (default http://localhost:8080)
  --users / LOAD_USERS          comma list of user counts      (default 1,5,10,20,50,100)
  --duration / LOAD_DURATION_S  seconds per step               (default 120)
  --warmup / LOAD_WARMUP_N      untimed warm-up frames         (default 5)
  --interval / LOAD_SAMPLE_S    resource sampling period (s)   (default 10)
  --out / LOAD_OUT_ROOT         parent of loadtest_<utc>/      (default ../results)
  --label / LOAD_LABEL          free text stored in steps.json (e.g. "MAX_SESSIONS=128")
Spawn rate = users of the step. Writes u<N>_stats.csv / _failures.csv / _exceptions.csv (locust), samples.jsonl
(docker stats + nvidia-smi, labelled with the step) and steps.json.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_HOST = "http://localhost:8080"
DEFAULT_USERS = "1,5,10,20,50,100"
DEFAULT_DURATION_S = 120
DEFAULT_WARMUP_N = 5
DEFAULT_SAMPLE_S = 10
STOP_TIMEOUT_S = 15            # locust waits this long for in-flight requests at the end of a step
SETTLE_S = 5                   # pause between steps
SAMPLE_CMD_TIMEOUT_S = 20
NVSMI_QUERY = "utilization.gpu,memory.used"


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=SAMPLE_CMD_TIMEOUT_S, check=False).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def sample_once(label: str) -> dict:
    dstats = []
    for line in _run(["docker", "stats", "--no-stream", "--format", "{{json .}}"]).splitlines():
        with contextlib.suppress(json.JSONDecodeError):
            dstats.append(json.loads(line))
    gpu = _run(["nvidia-smi", f"--query-gpu={NVSMI_QUERY}", "--format=csv,noheader,nounits"]).strip().splitlines()
    return {"ts": datetime.now(UTC).isoformat(), "step": label, "docker": dstats, "nvidia_smi": gpu[0] if gpu else None}


class Sampler(threading.Thread):
    def __init__(self, path: Path, interval: float):
        super().__init__(daemon=True)
        self.path, self.interval, self.label = path, interval, "idle"
        self._stop_ev = threading.Event()

    def run(self):
        with self.path.open("a", encoding="utf-8") as f:
            while not self._stop_ev.is_set():
                f.write(json.dumps(sample_once(self.label)) + "\n")
                f.flush()
                self._stop_ev.wait(self.interval)

    def stop(self):
        self._stop_ev.set()


def warm_up(host: str, n: int):
    import requests
    sys.path.insert(0, str(HERE))
    from frames import frames_from_env

    frames = frames_from_env()
    sid = "warmup-" + uuid.uuid4().hex
    for i in range(n):
        t = time.time()
        r = requests.post(f"{host}/api/frame", params={"session_id": sid}, timeout=120,
                          files={"file": ("w.png", frames[i % len(frames)], "image/png")})
        print(f"warm-up {i + 1}/{n}: HTTP {r.status_code} {time.time() - t:.2f}s", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default=os.environ.get("LOAD_HOST", DEFAULT_HOST))
    ap.add_argument("--users", default=os.environ.get("LOAD_USERS", DEFAULT_USERS))
    ap.add_argument("--duration", type=int, default=int(os.environ.get("LOAD_DURATION_S", DEFAULT_DURATION_S)))
    ap.add_argument("--warmup", type=int, default=int(os.environ.get("LOAD_WARMUP_N", DEFAULT_WARMUP_N)))
    ap.add_argument("--interval", type=float, default=float(os.environ.get("LOAD_SAMPLE_S", DEFAULT_SAMPLE_S)))
    ap.add_argument("--out", default=os.environ.get("LOAD_OUT_ROOT", str(HERE.parent / "results")))
    ap.add_argument("--label", default=os.environ.get("LOAD_LABEL", ""))
    a = ap.parse_args()
    steps = [int(x) for x in a.users.split(",") if x.strip()]
    out = Path(a.out) / f"loadtest_{utc_now()}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"output: {out}", flush=True)
    if a.warmup > 0:
        warm_up(a.host, a.warmup)

    sampler = Sampler(out / "samples.jsonl", a.interval)
    sampler.start()
    meta = []
    try:
        for n in steps:
            sampler.label = f"u{n}"
            t0 = datetime.now(UTC).isoformat()
            cmd = [sys.executable, "-m", "locust", "-f", str(HERE / "locustfile.py"), "--headless", "--host", a.host,
                   "-u", str(n), "-r", str(n), "-t", f"{a.duration}s", "--stop-timeout", str(STOP_TIMEOUT_S),
                   "--csv", str(out / f"u{n}"), "--only-summary"]
            print(f"step u{n}: {' '.join(cmd)}", flush=True)
            rc = subprocess.run(cmd, check=False).returncode
            meta.append({"users": n, "start": t0, "end": datetime.now(UTC).isoformat(), "locust_rc": rc})
            sampler.label = "idle"
            time.sleep(SETTLE_S)
    finally:
        sampler.stop()
        sampler.join(timeout=SAMPLE_CMD_TIMEOUT_S * 2)
        (out / "steps.json").write_text(json.dumps({"host": a.host, "duration_s": a.duration, "label": a.label, "steps": meta}, indent=1))
    print(f"done: {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
