"""Tests of scripts/weekly/autopilot.py: job selection, dependencies, disk / GPU exclusivity, STOP, finish + gate handling."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "weekly"))
import autopilot as ap  # noqa: E402


def q(tmp_path, jobs):
    d = tmp_path / "queue"
    d.mkdir(exist_ok=True)
    (d / "a.json").write_text(json.dumps({"jobs": jobs}))
    return d


def run(tmp_path, jobs, free=lambda p: 100.0, foreign=lambda pids: [], gate=lambda j, r: {"pass": True, "metric": "m", "value": 1}):
    started = []
    res = ap.tick(tmp_path / "root", q(tmp_path, jobs), launcher=lambda j, r: started.append(j["id"]) or 4242,
                  gate=gate, free=free, gpu_check=foreign)
    return res, started


def finish(tmp_path, jid, code=0):
    (tmp_path / "root" / "state" / f"{jid}.exit").write_text(str(code))


GPU = {"gpu": True}


def test_selection_order_and_exclusivity(tmp_path):
    jobs = [{"id": "g2", "cmd": "x", "needs": GPU, "prio": 2}, {"id": "g1", "cmd": "x", "needs": GPU, "prio": 1},
            {"id": "c1", "cmd": "x", "prio": 5}, {"id": "c2", "cmd": "x", "prio": 6}]
    _, started = run(tmp_path, jobs)
    assert started == ["g1", "c1"]
    _, started = run(tmp_path, jobs)           # both still running -> nothing new
    assert started == []


def test_dependencies_gate_and_after(tmp_path):
    jobs = [{"id": "a", "cmd": "x", "needs": GPU}, {"id": "b", "cmd": "x", "needs": GPU, "depends_on": ["a"]},
            {"id": "c", "cmd": "x", "needs": GPU, "after": ["a"], "prio": 200}]
    _, s = run(tmp_path, jobs)
    assert s == ["a"]
    finish(tmp_path, "a")
    res, s = run(tmp_path, jobs, gate=lambda j, r: {"pass": False, "metric": "mAP50", "value": 0.5})
    assert res["states"]["a"] == "done_fail"
    assert s == ["c"]                          # b needs a PASS, c only needs a finished
    st = json.loads((tmp_path / "root" / "status.json").read_text())
    b = [r for r in st["jobs"] if r["id"] == "b"][0]
    assert b["status"] == "pending" and "waits a" in b["why"]


def test_failed_exit_and_missing_marker_are_failed_not_retried(tmp_path):
    jobs = [{"id": "a", "cmd": "x"}, {"id": "m", "cmd": "x", "done_marker": str(tmp_path / "nope.txt"), "prio": 101}]
    run(tmp_path, jobs)
    finish(tmp_path, "a", code=3)
    res, s = run(tmp_path, jobs)
    assert res["states"]["a"] == "failed" and s == ["m"]
    finish(tmp_path, "m")
    res, s = run(tmp_path, jobs)
    assert res["states"]["m"] == "failed" and s == []
    assert "done_marker missing" in json.loads((tmp_path / "root" / "state" / "m.json").read_text())["why"]


def test_disk_block_stop_file_and_foreign_gpu(tmp_path):
    jobs = [{"id": "g", "cmd": "x", "needs": {"gpu": True, "disk_gb": 20, "disk_path": "D:/"}}, {"id": "c", "cmd": "x", "prio": 101}]
    res, s = run(tmp_path, jobs, free=lambda p: 5.0, foreign=lambda pids: [999])
    assert s == ["c"]
    assert any("foreign GPU" in n for n in res["notes"])
    (tmp_path / "root" / "STOP").write_text("")
    finish(tmp_path, "c")
    res, s = run(tmp_path, jobs)
    assert s == [] and any("STOP" in n for n in res["notes"])


def test_queue_validation(tmp_path):
    with pytest.raises(ValueError, match="duplicate"):
        ap.load_jobs(q(tmp_path, [{"id": "a", "cmd": "x"}, {"id": "a", "cmd": "y"}]))
    with pytest.raises(ValueError, match="unknown dependencies"):
        ap.load_jobs(q(tmp_path, [{"id": "a", "cmd": "x", "depends_on": ["zz"]}]))


def test_gate_parses_last_json_object(tmp_path, monkeypatch):
    class R:
        returncode = 0
        stdout = 'log line {"not": "it"}\nmore\n{"pass": true, "metric": "VAL F1", "value": 0.77}\n'
        stderr = ""
    monkeypatch.setattr(ap.subprocess, "run", lambda *a, **k: R())
    res = ap.run_gate({"gate_cmd": "whatever"}, tmp_path)
    assert res["pass"] is True and res["value"] == 0.77
    R.stdout = "no json here"
    assert ap.run_gate({"gate_cmd": "whatever"}, tmp_path)["pass"] is False


def test_real_launch_writes_exit_file(tmp_path):
    """End to end on Windows: a real pwsh window runs the command and writes the exit file."""
    import os
    import time
    if os.name != "nt":
        pytest.skip("windows console launch")
    root = tmp_path / "root"
    (root / "state").mkdir(parents=True)
    pids = []
    try:
        # PowerShell escapes a quote inside '...' by doubling it
        for jid, cmd, want in (("e2e", "Write-Output 'hello it''s ok'; exit 0", "0"), ("e2e3", "Write-Output boom; exit 3", "3")):
            pids.append(ap.launch({"id": jid, "cmd": cmd, "cwd": str(tmp_path)}, root))
            ex = root / "state" / f"{jid}.exit"
            for _ in range(60):
                if ex.exists():
                    break
                time.sleep(1)
            assert ex.exists() and ex.read_text().strip() == want
        assert "hello it's ok" in (root / "logs" / "e2e.log").read_text(encoding="utf-8", errors="replace")
    finally:
        for pid in pids:
            ap.subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)  # close the -NoExit test windows
