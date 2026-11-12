"""Summarize a loadtest_<utc>/ folder (locust CSVs + samples.jsonl) into summary.json and summary.md.

  python loadtest/summarize.py results/loadtest_<utc>
"""
from __future__ import annotations

import csv
import json
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

P95_LIMIT_MS = 1000.0     # first step where p95 of /api/frame exceeds this ...
FAIL_LIMIT_PCT = 1.0      # ... or failures (of /api/frame) exceed this percentage
FRAME_NAME = "/api/frame"
AGG_NAME = "Aggregated"
CMD_TIMEOUT_S = 20
MIB = {"B": 1 / 1048576, "KB": 1 / 1024, "KIB": 1 / 1024, "MB": 1.0, "MIB": 1.0, "GB": 1024.0, "GIB": 1024.0}
STATUS_RE = re.compile(r"HTTP (\d+)")


def _f(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def read_stats(path: Path) -> dict[str, dict]:
    """locust *_stats.csv -> {name: metrics}."""
    out = {}
    with path.open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            n, fails = _f(r["Request Count"]), _f(r["Failure Count"])
            out[r["Name"]] = {"requests": int(n), "failures": int(fails), "fail_pct": (100 * fails / n) if n else 0.0,
                              "rps": _f(r["Requests/s"]), "avg": _f(r["Average Response Time"]),
                              "p50": _f(r["50%"]), "p95": _f(r["95%"]), "p99": _f(r["99%"])}
    return out


def read_status_breakdown(path: Path) -> dict[str, int]:
    """locust *_failures.csv -> {'503': n, ...}; a message without 'HTTP <code>' is keyed by its first 80 chars."""
    out: dict[str, int] = {}
    if not path.exists():
        return out
    with path.open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            m = STATUS_RE.search(r["Error"])
            key = m.group(1) if m else r["Error"][:80]
            out[key] = out.get(key, 0) + int(_f(r["Occurrences"]))
    return out


def first_breach(steps: list[dict]) -> dict | None:
    for s in steps:
        f = s.get("frame") or {}
        reasons = []
        if f.get("p95", 0) > P95_LIMIT_MS:
            reasons.append(f"p95 {f['p95']:.0f} ms > {P95_LIMIT_MS:.0f} ms")
        if f.get("fail_pct", 0) > FAIL_LIMIT_PCT:
            reasons.append(f"failures {f['fail_pct']:.2f}% > {FAIL_LIMIT_PCT}%")
        if reasons:
            return {"users": s["users"], "reasons": reasons}
    return None


def _mem_mib(s: str) -> float:
    m = re.match(r"\s*([\d.]+)\s*([A-Za-z]+)", s or "")
    return float(m.group(1)) * MIB.get(m.group(2).upper(), 0.0) if m else 0.0


def peaks_per_step(samples: list[dict]) -> dict[str, dict]:
    """Peak GPU util/mem and container memory/CPU per step label (samples labelled 'idle' are skipped)."""
    out: dict[str, dict] = {}
    for s in samples:
        lab = s.get("step")
        if not lab or lab == "idle":
            continue
        p = out.setdefault(lab, {"samples": 0, "gpu_util_pct": 0.0, "gpu_mem_mib": 0.0, "containers_mem_mib": 0.0,
                                 "inference_mem_mib": 0.0, "inference_cpu_pct": 0.0, "gateway_cpu_pct": 0.0})
        p["samples"] += 1
        if s.get("nvidia_smi"):
            parts = [x.strip() for x in s["nvidia_smi"].split(",")]
            if len(parts) >= 2:
                p["gpu_util_pct"] = max(p["gpu_util_pct"], _f(parts[0]))
                p["gpu_mem_mib"] = max(p["gpu_mem_mib"], _f(parts[1]))
        total = 0.0
        for c in s.get("docker", []):
            mem = _mem_mib(c.get("MemUsage", "").split("/")[0])
            cpu = _f(str(c.get("CPUPerc", "0")).rstrip("%"))
            total += mem
            name = c.get("Name", "")
            if "inference" in name:
                p["inference_mem_mib"] = max(p["inference_mem_mib"], mem)
                p["inference_cpu_pct"] = max(p["inference_cpu_pct"], cpu)
            elif "gateway" in name:
                p["gateway_cpu_pct"] = max(p["gateway_cpu_pct"], cpu)
        p["containers_mem_mib"] = max(p["containers_mem_mib"], total)
    return out


def _cmd(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=CMD_TIMEOUT_S, check=False).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        m = re.search(r"model name\s*:\s*(.+)", cpuinfo.read_text(errors="ignore"))
        if m:
            return m.group(1).strip()
    if sys.platform == "win32":
        lines = _cmd(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"]).splitlines()
        if lines:
            return lines[0].strip()
    return platform.processor() or platform.machine()


def hardware() -> dict:
    try:
        import psutil
        ram_gib = round(psutil.virtual_memory().total / 2**30, 1)
        cores = (psutil.cpu_count(logical=False), psutil.cpu_count(logical=True))
    except ImportError:
        ram_gib, cores = None, (None, None)
    gpu = ""
    if shutil.which("nvidia-smi"):
        gpu = _cmd(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
    commit = _cmd(["git", "rev-parse", "--short", "HEAD"])
    return {"cpu": cpu_model(), "cores_physical": cores[0], "cores_logical": cores[1], "ram_gib": ram_gib,
            "gpu": gpu.splitlines()[0] if gpu else None, "git_commit": commit or None, "os": platform.platform()}


def locust_version() -> str | None:
    try:
        from importlib.metadata import version
        return version("locust")
    except Exception:  # noqa: BLE001
        return None


def summarize(folder: Path, with_hardware: bool = True) -> dict:
    meta_p = folder / "steps.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    samples_p = folder / "samples.jsonl"
    samples = [json.loads(x) for x in samples_p.read_text().splitlines() if x.strip()] if samples_p.exists() else []
    peaks = peaks_per_step(samples)
    steps = []
    for stats in sorted(folder.glob("u*_stats.csv"), key=lambda p: int(re.match(r"u(\d+)_", p.name).group(1))):
        n = int(re.match(r"u(\d+)_", stats.name).group(1))
        rows = read_stats(stats)
        steps.append({"users": n, "frame": rows.get(FRAME_NAME), "aggregated": rows.get(AGG_NAME),
                      "healthz": rows.get("/healthz"),
                      "status_codes": read_status_breakdown(folder / f"u{n}_failures.csv"),
                      "peaks": peaks.get(f"u{n}")})
    return {"folder": folder.name, "host": meta.get("host"), "duration_s": meta.get("duration_s"), "label": meta.get("label") or None,
            "thresholds": {"p95_ms": P95_LIMIT_MS, "failure_pct": FAIL_LIMIT_PCT, "scope": FRAME_NAME},
            "first_threshold_breach": first_breach(steps), "steps": steps, "locust_version": locust_version(),
            "hardware": hardware() if with_hardware else None}


def _row(label: str, users: int, m: dict | None) -> str:
    if not m:
        return f"| {users} | {label} | - | - | - | - | - | - | - |"
    return (f"| {users} | {label} | {m['requests']} | {m['rps']:.2f} | {m['avg']:.0f} | {m['p50']:.0f} | {m['p95']:.0f} | "
            f"{m['p99']:.0f} | {m['fail_pct']:.2f} |")


def to_markdown(s: dict) -> str:
    lines = [f"# Load test {s['folder']}" + (f" ({s['label']})" if s.get("label") else ""), ""]
    hw = s.get("hardware")
    if hw:
        lines += [f"Host: {hw['cpu']} ({hw['cores_physical']}C/{hw['cores_logical']}T), RAM {hw['ram_gib']} GiB, "
                  f"GPU {hw['gpu']}, commit {hw['git_commit']}, locust {s['locust_version']}, {s['host']}, "
                  f"{s['duration_s']} s per step.", ""]
    lines += ["| users | endpoint | requests | RPS | avg ms | p50 ms | p95 ms | p99 ms | failures % |",
              "|---|---|---|---|---|---|---|---|---|"]
    for st in s["steps"]:
        lines += [_row("/api/frame", st["users"], st["frame"]), _row("aggregated", st["users"], st["aggregated"])]
    t, b = s["thresholds"], s["first_threshold_breach"]
    verdict = f"first reached at {b['users']} users ({'; '.join(b['reasons'])})" if b else "none reached"
    lines += ["", f"Threshold ({t['scope']}: p95 > {t['p95_ms']:.0f} ms or failures > {t['failure_pct']}%): {verdict}", "",
              "| users | failure status codes | peak GPU util % | peak GPU mem MiB | peak containers mem MiB | "
              "peak inference mem MiB | peak inference CPU % |", "|---|---|---|---|---|---|---|"]
    for st in s["steps"]:
        p = st.get("peaks") or {}
        sc = ", ".join(f"{k}: {v}" for k, v in sorted(st["status_codes"].items())) or "none"
        lines.append(f"| {st['users']} | {sc} | {p.get('gpu_util_pct', '-')} | {p.get('gpu_mem_mib', '-')} | "
                     f"{p.get('containers_mem_mib', 0):.0f} | {p.get('inference_mem_mib', 0):.0f} | "
                     f"{p.get('inference_cpu_pct', '-')} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    folder = Path(argv[1])
    s = summarize(folder)
    (folder / "summary.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    md = to_markdown(s)
    (folder / "summary.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
