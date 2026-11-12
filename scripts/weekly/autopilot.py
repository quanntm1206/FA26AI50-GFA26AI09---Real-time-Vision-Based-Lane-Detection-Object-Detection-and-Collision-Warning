"""Week autopilot (2026-11-13..20, user away): runs the job queue of scripts/weekly/queue/*.json one tick at a time.

A tick is idempotent and safe to run from a scheduled task every few hours:
  1. read every job and its state (<root>/state/<id>.json, <id>.exit written by the job wrapper when the command ends);
  2. finished job -> exit code 0 and done_marker present -> run gate_cmd (stdout must contain a JSON object with "pass") ->
     status done_pass / done_fail (result in <root>/results/<id>.json); non-zero exit -> failed (never retried automatically:
     investigate the log first); running longer than max_hours -> stale (reported, not killed);
  3. unless <root>/STOP exists, start the best eligible job: dependencies done_pass ("depends_on") or finished in any way ("after"),
     enough free disk, at most one GPU job and one CPU job at a time, no foreign process on the GPU; the job runs in its own
     visible console window (pwsh -NoExit), output teed to <root>/logs/<id>.log;
  4. write <root>/status.md (table) and <root>/status.json.
Usage: python scripts/weekly/autopilot.py tick [--root E:/week_runs] [--queue scripts/weekly/queue] [--dry-run]
       python scripts/weekly/autopilot.py status [--root ...]
Job JSON (list or {"jobs": [...]}): id, area, title, cwd, cmd, needs {gpu: bool, disk_gb, disk_path}, depends_on [], after [],
prio (lower first), done_marker (path, optional), gate_cmd (optional), max_hours, report_to (session title).
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TERMINAL = {"done_pass", "done_fail", "failed"}


def now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def load_jobs(queue_dir: Path) -> list[dict]:
    jobs: list[dict] = []
    for f in sorted(queue_dir.glob("*.json")):
        data = json.loads(f.read_text(encoding="utf-8"))
        for j in data["jobs"] if isinstance(data, dict) else data:
            j.setdefault("needs", {})
            j.setdefault("depends_on", [])
            j.setdefault("after", [])
            j.setdefault("prio", 100)
            j.setdefault("max_hours", 48)
            j["_queue_file"] = f.name
            jobs.append(j)
    ids = [j["id"] for j in jobs]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        raise ValueError(f"duplicate job ids: {sorted(dup)}")
    known = set(ids)
    for j in jobs:
        missing = [d for d in j["depends_on"] + j["after"] if d not in known]
        if missing:
            raise ValueError(f"job {j['id']}: unknown dependencies {missing}")
    return jobs


def read_state(root: Path, jid: str) -> dict:
    p = root / "state" / f"{jid}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"status": "pending"}


def write_state(root: Path, jid: str, st: dict) -> None:
    (root / "state").mkdir(parents=True, exist_ok=True)
    (root / "state" / f"{jid}.json").write_text(json.dumps(st, indent=1), encoding="utf-8")


def run_gate(job: dict, root: Path) -> dict:
    if not job.get("gate_cmd"):
        return {"pass": True, "note": "no gate_cmd"}
    r = subprocess.run(["pwsh", "-NoProfile", "-Command", job["gate_cmd"]], cwd=job.get("cwd") or None,
                       capture_output=True, text=True, timeout=3600)
    out = r.stdout.strip()
    start, end = out.rfind("{"), out.rfind("}")
    # the gate prints one JSON object (last one wins); search backwards for a parsable object
    while start != -1:
        try:
            res = json.loads(out[start:end + 1])
            if isinstance(res, dict) and "pass" in res:
                res["gate_exit"] = r.returncode
                return res
        except json.JSONDecodeError:
            pass
        start = out.rfind("{", 0, start)
    return {"pass": False, "note": "gate printed no JSON with 'pass'", "gate_exit": r.returncode,
            "stdout_tail": out[-500:], "stderr_tail": r.stderr[-500:]}


def refresh(job: dict, root: Path, gate=run_gate) -> dict:
    """Update a running job from its .exit file / age; run the gate once it finished."""
    st = read_state(root, job["id"])
    if st["status"] != "running":
        return st
    ex = root / "state" / f"{job['id']}.exit"
    if ex.exists():
        code = int(ex.read_text().strip() or "1")
        st["finished"] = now()
        st["exit_code"] = code
        marker_ok = not job.get("done_marker") or Path(job["done_marker"]).exists()
        if code != 0 or not marker_ok:
            st["status"] = "failed"
            st["why"] = f"exit {code}" if code != 0 else f"done_marker missing: {job.get('done_marker')}"
        else:
            res = gate(job, root)
            (root / "results").mkdir(parents=True, exist_ok=True)
            (root / "results" / f"{job['id']}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
            st["status"] = "done_pass" if res.get("pass") else "done_fail"
            st["gate"] = {k: res[k] for k in res if k in ("pass", "metric", "value", "threshold", "note")}
        write_state(root, job["id"], st)
    else:
        started = dt.datetime.fromisoformat(st["started"])
        if (dt.datetime.now() - started).total_seconds() > job["max_hours"] * 3600 and not st.get("stale"):
            st["stale"] = True
            write_state(root, job["id"], st)
    return st


def free_gb(path: str) -> float:
    try:
        return shutil.disk_usage(path).free / 1e9
    except OSError:
        return 0.0


FOREIGN_GPU_MIB = 3000   # idle desktop on the RTX 5060 Ti uses ~1 GB; above this with no job of ours = someone else trains


def foreign_gpu_processes(our_pids: set[int]) -> list[str]:
    """Windows (WDDM) lists every desktop app as a GPU process, so use memory: busy when > FOREIGN_GPU_MIB and no job of ours runs."""
    if our_pids:
        return []
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True,
                             timeout=30).stdout
        used = max(int(x) for x in out.split() if x.strip().isdigit())
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return []
    return [f"{used} MiB used"] if used > FOREIGN_GPU_MIB else []


def eligible(job: dict, states: dict[str, dict], free=free_gb) -> tuple[bool, str]:
    st = states[job["id"]]
    if st["status"] != "pending":
        return False, st["status"]
    for d in job["depends_on"]:
        if states[d]["status"] != "done_pass":
            return False, f"waits {d} (done_pass)"
    for d in job["after"]:
        if states[d]["status"] not in TERMINAL:
            return False, f"waits {d} (finished)"
    need = float(job["needs"].get("disk_gb", 0))
    if need and free(job["needs"].get("disk_path", "C:/")) < need:
        return False, f"blocked: disk < {need} GB on {job['needs'].get('disk_path')}"
    return True, "ready"


def pick(jobs: list[dict], states: dict[str, dict], gpu_foreign: bool, free=free_gb) -> list[dict]:
    """At most one GPU and one CPU job running at a time; lowest prio first."""
    running = [j for j in jobs if states[j["id"]]["status"] == "running"]
    gpu_busy = gpu_foreign or any(j["needs"].get("gpu") for j in running)
    cpu_busy = any(not j["needs"].get("gpu") for j in running)
    out = []
    for j in sorted(jobs, key=lambda x: (x["prio"], x["id"])):
        ok, _ = eligible(j, states, free)
        if not ok:
            continue
        if j["needs"].get("gpu"):
            if gpu_busy:
                continue
            gpu_busy = True
        else:
            if cpu_busy:
                continue
            cpu_busy = True
        out.append(j)
    return out


def launch(job: dict, root: Path) -> int:
    (root / "logs").mkdir(parents=True, exist_ok=True)
    log = root / "logs" / f"{job['id']}.log"
    ex = root / "state" / f"{job['id']}.exit"
    if ex.exists():
        ex.unlink()
    title = f"week {job['id']} {job.get('title', '')}"[:80].replace("'", "")
    # the job command runs in a child pwsh (-EncodedCommand: no quoting issues; an `exit` in the job cannot close this window),
    # this visible window tees its output to the log and records the exit code
    enc = base64.b64encode(job["cmd"].encode("utf-16-le")).decode("ascii")
    cwd = str(job.get("cwd") or root).replace("'", "''")
    script = (f"$Host.UI.RawUI.WindowTitle = '{title}'; Set-Location -LiteralPath '{cwd}'; "
              f"& pwsh -NoProfile -ExecutionPolicy Bypass -EncodedCommand {enc} 2>&1 | Tee-Object -FilePath '{log}' -Append; "
              f"$code = $LASTEXITCODE; Set-Content -LiteralPath '{ex}' $code; Write-Output \"== job {job['id']} exit $code ==\"")
    flags = subprocess.CREATE_NEW_CONSOLE if os.name == "nt" else 0
    p = subprocess.Popen(["pwsh", "-NoExit", "-ExecutionPolicy", "Bypass", "-Command", script], creationflags=flags)
    return p.pid


def write_status(jobs: list[dict], states: dict[str, dict], root: Path, notes: list[str]) -> None:
    rows = []
    for j in sorted(jobs, key=lambda x: (x["prio"], x["id"])):
        st = states[j["id"]]
        gate = st.get("gate", {})
        why = st.get("why") or ("STALE > max_hours" if st.get("stale") else eligible(j, states)[1] if st["status"] == "pending" else "")
        rows.append({"id": j["id"], "area": j.get("area"), "title": j.get("title"), "status": st["status"], "started": st.get("started"),
                     "finished": st.get("finished"), "gate": gate, "why": why, "report_to": j.get("report_to")})
    (root / "status.json").write_text(json.dumps({"updated": now(), "notes": notes, "jobs": rows}, indent=1), encoding="utf-8")
    lines = [f"# Week autopilot status ({now()})", ""] + [f"- {n}" for n in notes] + ["",
             "| id | area | title | status | started | finished | gate | note |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        g = r["gate"]
        gs = "" if not g else f"{'PASS' if g.get('pass') else 'FAIL'} {g.get('metric', '')} {g.get('value', '')}".strip()
        lines.append(f"| {r['id']} | {r['area']} | {r['title']} | {r['status']} | {r['started'] or ''} | {r['finished'] or ''} | {gs} | {r['why']} |")
    (root / "status.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def tick(root: Path, queue: Path, dry_run: bool = False, launcher=launch, gate=run_gate, free=free_gb, gpu_check=foreign_gpu_processes) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    jobs = load_jobs(queue)
    states = {j["id"]: refresh(j, root, gate) for j in jobs}
    notes = []
    by_id = {j["id"]: j for j in jobs}
    our_pids = {s.get("pid") for k, s in states.items() if s["status"] == "running" and s.get("pid") and by_id[k]["needs"].get("gpu")}
    started = []
    if (root / "STOP").exists():
        notes.append("STOP file present: no new job started")
    else:
        foreign = gpu_check(our_pids)
        if foreign:
            notes.append(f"foreign GPU processes {foreign}: no new GPU job")
        for j in pick(jobs, states, bool(foreign), free):
            if dry_run:
                notes.append(f"would start {j['id']}")
                continue
            pid = launcher(j, root)
            states[j["id"]] = {"status": "running", "started": now(), "pid": pid}
            write_state(root, j["id"], states[j["id"]])
            started.append(j["id"])
    if started:
        notes.append(f"started {started}")
    write_status(jobs, states, root, notes)
    return {"started": started, "notes": notes, "states": {k: v["status"] for k, v in states.items()}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["tick", "status"])
    ap.add_argument("--root", type=Path, default=Path(os.environ.get("WEEK_ROOT", "E:/week_runs")))
    ap.add_argument("--queue", type=Path, default=HERE / "queue")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.cmd == "status":
        print((a.root / "status.md").read_text(encoding="utf-8") if (a.root / "status.md").exists() else "no status yet")
        return 0
    print(json.dumps(tick(a.root, a.queue, a.dry_run), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
