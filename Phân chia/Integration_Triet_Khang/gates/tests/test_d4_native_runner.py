"""Native WSL runner (run_native.sh). No Docker, torch, or GPU."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[2]
D4 = PKG / "docker" / "d4-train"
SCRIPT = D4 / "run_native.sh"
sys.path[:0] = [str(D4)]
import d4_job  # noqa: E402

JOB_ID = "d4_foldA_s17_maskon"


def _require_bash() -> str:
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash is not available")
    return bash


def _sh_quote(text: str) -> str:
    return "'" + text.replace("'", "'\"'\"'") + "'"


def _posix(path: Path) -> str:
    # bash.exe on Windows drops arguments after -c, so the path is inlined.
    # Inside WSL the path is already posix; wslpath -u would prefix /mnt again.
    raw = str(path.resolve())
    if raw.startswith("/"):
        return raw
    for tool in ("wslpath", "cygpath"):
        proc = subprocess.run(
            ["bash", "-c", tool + " -u " + _sh_quote(raw)],
            check=False, capture_output=True, text=True, encoding="utf-8",
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    text = Path(raw).as_posix()
    if len(text) >= 2 and text[1] == ":":
        return "/mnt/" + text[0].lower() + text[2:]
    return text


def _install_stub(argv_log: str, torch: str, ultra: str) -> str:
    # Versions and the argv log path are baked in. WSL does not inherit arbitrary
    # Windows environment variables, so the stub cannot read FAKE_TORCH or ARGV_LOG.
    body = """#!/usr/bin/env bash
{
  printf 'CALL'
  for arg in "$@"; do
        printf '\\t%%s' "$arg"
  done
  printf '\\n'
} >> %s
if [[ "${1:-}" == "-c" ]]; then
  if printf '%%s' "${2:-}" | grep -q NATIVE_RUNNER_META; then
    printf '%%s\\n' '{"pip_freeze_sha256":"abc","gpu":"cpu","hostname":"testhost"}'
    exit 0
  fi
  printf '%%s\\n' %s
  printf '%%s\\n' %s
  exit 0
fi
exit 0
""" % (_sh_quote(argv_log), _sh_quote(torch), _sh_quote(ultra))
    proc = subprocess.run(
        ["bash", "-c", "mktemp"],
        check=True, capture_output=True, text=True, encoding="utf-8",
    )
    stub = proc.stdout.strip()
    subprocess.run(
        ["bash", "-c", "cat > " + _sh_quote(stub) + " && chmod +x " + _sh_quote(stub)],
        input=body.encode("utf-8"),
        check=True,
    )
    return stub


def _remove_stub(stub: str) -> None:
    if stub:
        subprocess.run(
            ["bash", "-c", "rm -f " + _sh_quote(stub)],
            check=False, capture_output=True, text=True,
        )


def _train_argv(paths: dict) -> list[str]:
    captured: list[list[str]] = []

    class _Mod:
        @staticmethod
        def main(argv):
            captured.append(list(argv))
            return 0

    original = d4_job._load_train_d4
    d4_job._load_train_d4 = lambda: _Mod
    try:
        d4_job.train_job({"id": JOB_ID}, paths)
    finally:
        d4_job._load_train_d4 = original
    assert captured, "train_job did not call train_d4"
    return captured[0]


def _layout(tmp: Path) -> dict[str, Path]:
    pack = tmp / "pack"
    bdd = tmp / "bdd"
    pack.mkdir()
    bdd.mkdir()
    parent = tmp / "d1_rfs_best.pt"
    parent.write_bytes(b"parent-weights")
    out = tmp / "out"
    out.mkdir()
    return {"pack": pack, "bdd": bdd, "parent": parent, "out": out}


def _write_jobs(path: Path, jobs: list[dict]) -> None:
    path.write_text(
        json.dumps({"schema": "d4-jobs-v1", "jobs": jobs}) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _invoke(
    tmp: Path,
    args: list[str],
    *,
    torch: str = "2.11.0+cu128",
    ultra: str = "8.4.171",
):
    bash = _require_bash()
    argv_log = tmp / "argv.log"
    stub = _install_stub(_posix(argv_log), torch, ultra)
    try:
        proc = subprocess.run(
            [bash, _posix(SCRIPT), *args, "--python", stub],
            check=False, capture_output=True, text=True, encoding="utf-8",
        )
    finally:
        _remove_stub(stub)
    log = argv_log.read_text(encoding="utf-8") if argv_log.exists() else ""
    return proc, log, stub


def _train_calls(log: str) -> list[list[str]]:
    calls = []
    for line in log.splitlines():
        parts = line.split("\t")
        if parts and parts[0] == "CALL" and any(part.endswith("train_d4.py") for part in parts):
            calls.append(parts[1:])
    return calls


def test_posix_leaves_linux_path_unchanged():
    raw = Path("/mnt/e/example-not-created")
    resolved = str(raw.resolve())
    if not resolved.startswith("/"):
        pytest.skip("not a posix host")
    got = _posix(raw)
    assert got == resolved
    assert "/mnt/e/mnt/" not in got


def test_run_native_sh_contract():
    data = SCRIPT.read_bytes()
    assert b"\r" not in data, "run_native.sh must be LF"
    assert data.endswith(b"\n")
    text = data.decode("utf-8")
    assert 'PARENT_SHA_PREFIX="f5d7772fcc0bdfa5478bab06559321322dd8b6ed3ffb192b44b8586499178f89"' in text
    # full digest is the verified sha256 of the D1 parent (local + Drive copy), not a guess
    readme = (D4 / "README.md").read_text(encoding="utf-8")
    assert "run_native.sh" in readme and "m1_quan" in readme and "m2_friend" in readme
    assert "khác stack giữa 2 máy không vào kết luận" in readme
    assert b"\r" not in (D4 / "README.md").read_bytes()


def test_version_gate_exits_2(tmp_path: Path):
    proc, log, _stub = _invoke(
        tmp_path,
        [
            "--machine", "m1_quan",
            "--pack", "/no/such/pack",
            "--bdd", "/no/such/bdd",
            "--parent", "/no/such/parent.pt",
            "--out", "/no/such/out",
            "--step", "run",
        ],
        torch="0.0.0",
        ultra="9.9.9",
    )
    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert "0.0.0" in proc.stdout and "9.9.9" in proc.stdout
    assert "train_d4.py" not in log


def test_pending_data_exits_3_and_runs_nothing(tmp_path: Path):
    paths = _layout(tmp_path)
    jobs = tmp_path / "jobs_pending.json"
    doc = json.loads((D4 / "jobs.json").read_text(encoding="utf-8"))
    for job in doc["jobs"]:
        if str(job["id"]).startswith("d4_fold") or str(job["id"]).startswith("d41_"):
            job["status"] = "pending_data"
    jobs.write_text(json.dumps(doc) + "\n", encoding="utf-8", newline="\n")
    proc, log, _stub = _invoke(
        tmp_path,
        [
            "--machine", "m1_quan",
            "--pack", _posix(paths["pack"]),
            "--bdd", _posix(paths["bdd"]),
            "--parent", _posix(paths["parent"]),
            "--out", _posix(paths["out"]),
            "--jobs", _posix(jobs),
            "--step", "run",
        ],
    )
    assert proc.returncode == 3, proc.stdout + proc.stderr
    assert "pending_data" in proc.stdout
    assert "no job ran" in proc.stdout
    assert re.search(r"^JOB d4_foldA_s17_maskon skipped [0-9]+$", proc.stdout, re.M)
    assert "d4_foldB_" not in proc.stdout
    assert "smoke_m1_quan" not in proc.stdout
    assert _train_calls(log) == []


def test_ready_job_calls_train_d4_with_d4_job_args(tmp_path: Path):
    paths = _layout(tmp_path)
    jobs = tmp_path / "jobs.json"
    _write_jobs(jobs, [
        {"id": "smoke_m1_quan", "machine": "m1_quan", "status": "ready"},
        {"id": "d4_foldB_s17_maskon", "machine": "m2_friend", "status": "ready"},
        {"id": JOB_ID, "machine": "m1_quan", "status": "ready"},
    ])
    pack, bdd, parent, out = (_posix(paths[name]) for name in ("pack", "bdd", "parent", "out"))
    jobs_posix = _posix(jobs)
    proc, log, stub = _invoke(
        tmp_path,
        [
            "--machine", "m1_quan",
            "--pack", pack,
            "--bdd", bdd,
            "--parent", parent,
            "--out", out,
            "--jobs", jobs_posix,
            "--step", "run",
        ],
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert re.search(rf"^JOB {JOB_ID} done [0-9]+$", proc.stdout, re.M)
    calls = _train_calls(log)
    assert len(calls) == 1
    expected = _train_argv({
        "jobs": jobs_posix,
        "pack": pack,
        "bdd": bdd,
        "parent": parent,
        "out": f"{out}/{JOB_ID}",
    })
    assert calls[0][1:] == expected
    assert calls[0][0].endswith("train_d4.py")
    assert "--resume" not in calls[0]
    assert "--data" not in calls[0] and "--smoke" not in calls[0] and "--batch" not in calls[0]
    logs = list((paths["out"] / "logs").iterdir())
    assert len(logs) == 1 and logs[0].name.startswith(JOB_ID + "_")
    runner = json.loads((paths["out"] / JOB_ID / "runner.json").read_text(encoding="utf-8"))
    assert runner["runner"] == "native-wsl"
    assert runner["python"] == stub
    assert runner["pip_freeze_sha256"] == "abc"
    assert runner["hostname"] == "testhost"
    assert runner["gpu"] == "cpu"


def test_resume_flag_when_last_pt_exists(tmp_path: Path):
    paths = _layout(tmp_path)
    jobs = tmp_path / "jobs.json"
    _write_jobs(jobs, [{"id": JOB_ID, "machine": "m1_quan", "status": "ready"}])
    weights = paths["out"] / JOB_ID / "weights"
    weights.mkdir(parents=True)
    (weights / "last.pt").write_bytes(b"checkpoint")
    pack, bdd, parent, out = (_posix(paths[name]) for name in ("pack", "bdd", "parent", "out"))
    jobs_posix = _posix(jobs)
    proc, log, _stub = _invoke(
        tmp_path,
        [
            "--machine", "m1_quan",
            "--pack", pack,
            "--bdd", bdd,
            "--parent", parent,
            "--out", out,
            "--jobs", jobs_posix,
            "--step", "run",
        ],
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "resume" in proc.stdout
    calls = _train_calls(log)
    assert len(calls) == 1
    expected = _train_argv({
        "jobs": jobs_posix,
        "pack": pack,
        "bdd": bdd,
        "parent": parent,
        "out": f"{out}/{JOB_ID}",
        "resume": True,
    })
    assert calls[0][1:] == expected
    assert calls[0][-2:] == ["--resume"] or calls[0][-1] == "--resume"


def test_existing_result_json_is_skipped(tmp_path: Path):
    paths = _layout(tmp_path)
    jobs = tmp_path / "jobs.json"
    _write_jobs(jobs, [{"id": JOB_ID, "machine": "m1_quan", "status": "ready"}])
    job_out = paths["out"] / JOB_ID
    job_out.mkdir()
    (job_out / "result.json").write_text("{}\n", encoding="utf-8", newline="\n")
    proc, log, _stub = _invoke(
        tmp_path,
        [
            "--machine", "m1_quan",
            "--pack", _posix(paths["pack"]),
            "--bdd", _posix(paths["bdd"]),
            "--parent", _posix(paths["parent"]),
            "--out", _posix(paths["out"]),
            "--jobs", _posix(jobs),
            "--step", "run",
        ],
    )
    assert proc.returncode == 3, proc.stdout + proc.stderr
    assert re.search(rf"^JOB {JOB_ID} skipped [0-9]+$", proc.stdout, re.M)
    assert "result json exists" in proc.stdout
    assert _train_calls(log) == []
    assert not (paths["out"] / "logs").exists()


def test_jobs_prefix_trains_only_matching_ids(tmp_path: Path):
    paths = _layout(tmp_path)
    jobs = tmp_path / "jobs.json"
    _write_jobs(jobs, [
        {"id": "d4_foldA_s17_maskon", "machine": "m1_quan", "status": "ready"},
        {"id": "d41_foldA_s17_maskon", "machine": "m1_quan", "status": "ready"},
        {"id": "d41_foldA_s29_maskon", "machine": "m1_quan", "status": "ready"},
    ])
    proc, log, _stub = _invoke(
        tmp_path,
        [
            "--machine", "m1_quan",
            "--pack", _posix(paths["pack"]),
            "--bdd", _posix(paths["bdd"]),
            "--parent", _posix(paths["parent"]),
            "--out", _posix(paths["out"]),
            "--jobs", _posix(jobs),
            "--jobs-prefix", "d41_",
            "--step", "run",
        ],
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "d4_foldA_s17_maskon" not in proc.stdout
    assert re.search(r"^JOB d41_foldA_s17_maskon done [0-9]+$", proc.stdout, re.M)
    assert re.search(r"^JOB d41_foldA_s29_maskon done [0-9]+$", proc.stdout, re.M)
    calls = _train_calls(log)
    assert len(calls) == 2
    joined = "\n".join(" ".join(call) for call in calls)
    assert "d41_foldA_s17_maskon" in joined and "d41_foldA_s29_maskon" in joined
    assert "d4_foldA_s17_maskon" not in joined
