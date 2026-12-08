from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "scripts" / "run_fly_looming_v2.ps1"
WORKER = ROOT / "scripts" / "run_fly_looming_v2_worker.ps1"
WATCHER = ROOT / "scripts" / "watch_fly_looming_v2.ps1"


def _pwsh() -> str:
    executable = shutil.which("pwsh") or shutil.which("powershell")
    if executable is None:
        pytest.skip("PowerShell is required for the Fly-Looming V2 process tests")
    return executable


def _run_script(script: Path, *args: object) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [_pwsh(), "-NoLogo", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script), *map(str, args)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=20,
        check=False,
    )


def _write_visible_diagnose_smoke(artifact_root: Path, run_id: str) -> Path:
    run_dir = artifact_root / run_id
    run_dir.mkdir(parents=True)
    expected_title = f"Fly Looming V2 {run_id}"
    (run_dir / "run_status.json").write_text(
        json.dumps({
            "schema": "fly_looming_v2_run_status",
            "run_id": run_id,
            "phase": "Diagnose",
            "status": "complete",
            "exit_code": 0,
            "protocol_version": 2,
            "worker_pid": os.getpid(),
        }),
        encoding="utf-8",
    )
    (run_dir / "smoke_artifact.json").write_text(
        json.dumps({
            "schema": "fly_looming_v2_diagnostic_smoke",
            "run_id": run_id,
            "phase": "Diagnose",
            "exit_code": 0,
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "dev_grid_started": False,
            "validation_consumed": False,
        }),
        encoding="utf-8",
    )
    (run_dir / "launcher_metadata.json").write_text(
        json.dumps({
            "schema": "fly_looming_v2_launcher_metadata",
            "run_id": run_id,
            "phase": "Diagnose",
            "monitor_kind": "wsl_terminal",
            "monitor_pid": 2_147_483_647,
            "monitor_open_requested": True,
            "monitor_expected_title": expected_title,
            "worker_pid": os.getpid(),
        }),
        encoding="utf-8",
    )
    (run_dir / "monitor_presence.json").write_text(
        json.dumps({
            "schema": "fly_looming_v2_monitor_presence",
            "run_id": run_id,
            "monitor_pid": 2_147_483_647,
            "monitor_kind": "wsl_terminal",
            "interactive": True,
            "visible_window_confirmed": True,
            "visible_window_title": expected_title,
            "visible_window_handle": 12345,
            "visible_window_pid": 2_147_483_647,
            "window_proof_method": "win32_visible_title_match",
            "phase_observed": "Diagnose",
            "status_observed": "complete",
            "exit_code_observed": 0,
            "updated_at_utc": (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat(),
        }),
        encoding="utf-8",
    )
    return run_dir


def test_dry_run_reports_unicode_paths_without_creating_run_artifacts(tmp_path: Path) -> None:
    artifact_root = tmp_path / "thử nghiệm" / "runs"
    result = _run_script(
        LAUNCHER,
        "-Phase",
        "Diagnose",
        "-RunId",
        "unicode_smoke",
        "-ArtifactRoot",
        artifact_root,
        "-DryRun",
        "-NoMonitor",
    )

    assert result.returncode == 0, result.stderr
    assert str((artifact_root / "unicode_smoke").resolve()) in result.stdout
    assert "run_fly_looming_v2_worker.ps1" in result.stdout
    assert not artifact_root.exists()


def test_dev_dry_run_reports_missing_visible_monitor_smoke_gate(tmp_path: Path) -> None:
    artifact_root = tmp_path / "runs"
    result = _run_script(
        LAUNCHER,
        "-Phase",
        "Dev",
        "-RunId",
        "dev_without_smoke",
        "-ArtifactRoot",
        artifact_root,
        "-DryRun",
        "-NoMonitor",
    )

    assert result.returncode == 0, result.stderr
    assert "monitor_smoke_gate=blocked" in result.stdout
    assert "visible" in result.stdout.lower()
    assert not artifact_root.exists()


def test_dev_dry_run_accepts_persisted_visible_monitor_smoke_evidence(
    tmp_path: Path,
) -> None:
    artifact_root = tmp_path / "runs"
    _write_visible_diagnose_smoke(artifact_root, "successful_monitor_smoke")

    result = _run_script(
        LAUNCHER,
        "-Phase",
        "Dev",
        "-RunId",
        "dev_after_smoke",
        "-ArtifactRoot",
        artifact_root,
        "-DryRun",
        "-NoMonitor",
    )

    assert result.returncode == 0, result.stderr
    assert "monitor_smoke_gate=passed" in result.stdout
    assert "successful_monitor_smoke" in result.stdout
    assert not (artifact_root / "dev_after_smoke").exists()


def test_launcher_refuses_existing_run_directory_without_resume(tmp_path: Path) -> None:
    artifact_root = tmp_path / "runs"
    run_dir = artifact_root / "collision"
    run_dir.mkdir(parents=True)
    marker = run_dir / "keep.txt"
    marker.write_text("preserve me", encoding="utf-8")

    result = _run_script(
        LAUNCHER,
        "-Phase",
        "Diagnose",
        "-RunId",
        "collision",
        "-ArtifactRoot",
        artifact_root,
        "-NoMonitor",
    )

    assert result.returncode != 0
    assert "refusing to overwrite" in (result.stdout + result.stderr).lower()
    assert marker.read_text(encoding="utf-8") == "preserve me"


@pytest.mark.skipif(
    os.name != "nt",
    reason="launcher starts the worker with Start-Process -WindowStyle, which PowerShell supports only on Windows",
)
def test_launcher_worker_smoke_writes_status_logs_and_artifact(tmp_path: Path) -> None:
    artifact_root = tmp_path / "smoke runs"
    run_id = "monitor_smoke"
    result = _run_script(
        LAUNCHER,
        "-Phase",
        "Diagnose",
        "-RunId",
        run_id,
        "-ArtifactRoot",
        artifact_root,
        "-NoMonitor",
    )
    assert result.returncode == 0, result.stderr

    run_dir = artifact_root / run_id
    status_path = run_dir / "run_status.json"
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if status_path.is_file():
            status = json.loads(status_path.read_text(encoding="utf-8"))
            if status.get("status") in {"complete", "failed", "interrupted"}:
                break
        time.sleep(0.1)

    assert status_path.is_file()
    status = json.loads(status_path.read_text(encoding="utf-8"))
    assert status["status"] == "complete"
    assert status["exit_code"] == 0
    assert isinstance(status["worker_pid"], int) and status["worker_pid"] > 0
    assert "monitor_kind" not in status
    assert "monitor_pid" not in status
    launch_metadata = json.loads(
        (run_dir / "launcher_metadata.json").read_text(encoding="utf-8")
    )
    assert launch_metadata["schema"] == "fly_looming_v2_launcher_metadata"
    assert launch_metadata["worker_pid"] == status["worker_pid"]
    assert launch_metadata["monitor_pid"] is None
    assert (run_dir / "logs" / "run.log").is_file()
    assert (run_dir / "logs" / "stderr.log").is_file()
    assert (run_dir / "smoke_artifact.json").is_file()

    monitor = _run_script(WATCHER, "-RunDir", run_dir, "-Once")
    assert monitor.returncode == 0, monitor.stderr
    assert monitor.stdout == ""
    presence = json.loads((run_dir / "monitor_presence.json").read_text(encoding="utf-8"))
    assert presence["schema"] == "fly_looming_v2_monitor_presence"
    assert presence["run_id"] == run_id
    assert presence["monitor_kind"] == "wsl_terminal"
    assert presence["interactive"] is False
    assert presence["visible_window_confirmed"] is False
    assert presence["phase_observed"] == "Diagnose"
    assert presence["status_observed"] == "complete"
    assert presence["exit_code_observed"] == 0
    assert isinstance(presence["visible_window_confirmed"], bool)
    assert isinstance(presence["visible_window_handle"], int)


def test_worker_can_run_diagnostic_smoke_without_grid_or_validation(tmp_path: Path) -> None:
    artifact_root = tmp_path / "direct worker"
    result = _run_script(
        WORKER,
        "-Phase",
        "Diagnose",
        "-RunId",
        "direct_smoke",
        "-ArtifactRoot",
        artifact_root,
    )

    assert result.returncode == 0, result.stderr
    status = json.loads((artifact_root / "direct_smoke" / "run_status.json").read_text(encoding="utf-8"))
    assert status["status"] == "complete"
    assert status["candidate_total"] == 0


def test_direct_worker_dev_without_visible_smoke_fails_before_creating_run(
    tmp_path: Path,
) -> None:
    artifact_root = tmp_path / "runs"
    run_id = "direct_dev_without_visible_smoke"

    result = _run_script(
        WORKER,
        "-Phase",
        "Dev",
        "-RunId",
        run_id,
        "-ArtifactRoot",
        artifact_root,
        "-RepoRoot",
        tmp_path,
    )

    assert result.returncode != 0
    assert "visible diagnose monitor smoke" in (result.stdout + result.stderr).lower()
    assert not (artifact_root / run_id).exists()


def test_worker_accepts_valid_launcher_handoff_before_evaluator_start(
    tmp_path: Path,
) -> None:
    artifact_root = tmp_path / "runs"
    _write_visible_diagnose_smoke(artifact_root, "launcher_handoff_smoke")
    run_id = "dev_with_launcher_handoff"
    run_dir = artifact_root / run_id
    run_dir.mkdir()
    (run_dir / "launcher_metadata.json").write_text(
        json.dumps({
            "schema": "fly_looming_v2_launcher_metadata",
            "phase": "Dev",
            "run_id": run_id,
            "monitor_kind": "wsl_terminal",
            "monitor_open_requested": False,
            "monitor_expected_title": f"Fly Looming V2 {run_id}",
        }),
        encoding="utf-8",
    )

    result = _run_script(
        WORKER,
        "-Phase",
        "Dev",
        "-RunId",
        run_id,
        "-ArtifactRoot",
        artifact_root,
        "-RunDir",
        run_dir,
        "-RepoRoot",
        tmp_path,
        "-LauncherStart",
    )

    combined_output = (result.stdout + result.stderr).lower()
    assert result.returncode != 0
    assert "visible diagnose monitor smoke" not in combined_output
    assert "could not acquire exclusive worker lock" not in combined_output
    assert json.loads((run_dir / "run_status.json").read_text(encoding="utf-8"))["status"] == "failed"
    assert "worker_started" in (run_dir / "logs" / "run.log").read_text(encoding="utf-8")


@pytest.mark.parametrize("invalid_evidence", ["stale", "unproven_window"])
def test_worker_rejects_stale_or_unproven_diagnose_evidence(
    tmp_path: Path,
    invalid_evidence: str,
) -> None:
    artifact_root = tmp_path / "runs"
    smoke_run_dir = _write_visible_diagnose_smoke(artifact_root, f"invalid_{invalid_evidence}")
    smoke = json.loads((smoke_run_dir / "smoke_artifact.json").read_text(encoding="utf-8"))
    presence_path = smoke_run_dir / "monitor_presence.json"
    presence = json.loads(presence_path.read_text(encoding="utf-8"))
    if invalid_evidence == "stale":
        smoke["completed_at_utc"] = "2000-01-01T00:00:00+00:00"
        (smoke_run_dir / "smoke_artifact.json").write_text(json.dumps(smoke), encoding="utf-8")
    else:
        presence["window_proof_method"] = "unverified"
        presence_path.write_text(json.dumps(presence), encoding="utf-8")

    run_id = f"dev_reject_{invalid_evidence}"
    run_dir = artifact_root / run_id
    run_dir.mkdir()
    (run_dir / "launcher_metadata.json").write_text(
        json.dumps({
            "schema": "fly_looming_v2_launcher_metadata",
            "phase": "Dev",
            "run_id": run_id,
            "monitor_kind": "wsl_terminal",
            "monitor_open_requested": False,
            "monitor_expected_title": f"Fly Looming V2 {run_id}",
        }),
        encoding="utf-8",
    )

    result = _run_script(
        WORKER,
        "-Phase",
        "Dev",
        "-RunId",
        run_id,
        "-ArtifactRoot",
        artifact_root,
        "-RunDir",
        run_dir,
        "-RepoRoot",
        tmp_path,
        "-LauncherStart",
    )

    assert result.returncode != 0
    assert "visible diagnose monitor smoke" in (result.stdout + result.stderr).lower()
    assert not (run_dir / "run_status.json").exists()
    assert not (run_dir / "logs").exists()


def test_worker_refuses_existing_status_without_resume_and_preserves_files(
    tmp_path: Path,
) -> None:
    artifact_root = tmp_path / "runs"
    run_id = "existing_without_resume"
    run_dir = artifact_root / run_id
    logs = run_dir / "logs"
    logs.mkdir(parents=True)
    status_path = run_dir / "run_status.json"
    status_bytes = json.dumps({
        "schema": "fly_looming_v2_run_status",
        "run_id": run_id,
        "phase": "Diagnose",
        "status": "complete",
        "exit_code": 0,
        "worker_pid": os.getpid(),
    }).encode("utf-8")
    status_path.write_bytes(status_bytes)
    run_log = logs / "run.log"
    stderr_log = logs / "stderr.log"
    run_log.write_text("prior run log\n", encoding="utf-8")
    stderr_log.write_text("prior stderr\n", encoding="utf-8")

    result = _run_script(
        WORKER,
        "-Phase",
        "Diagnose",
        "-RunId",
        run_id,
        "-ArtifactRoot",
        artifact_root,
    )

    assert result.returncode != 0
    assert "resume" in result.stderr.lower()
    assert status_path.read_bytes() == status_bytes
    assert run_log.read_text(encoding="utf-8") == "prior run log\n"
    assert stderr_log.read_text(encoding="utf-8") == "prior stderr\n"
    assert not (run_dir / "smoke_artifact.json").exists()


@pytest.mark.parametrize("run_state", ["running", "complete"])
def test_worker_refuses_unsafe_resume_state_without_mutating_run(
    tmp_path: Path,
    run_state: str,
) -> None:
    artifact_root = tmp_path / "runs"
    run_id = f"unsafe_resume_{run_state}"
    run_dir = artifact_root / run_id
    logs = run_dir / "logs"
    logs.mkdir(parents=True)
    status_path = run_dir / "run_status.json"
    status_bytes = json.dumps({
        "schema": "fly_looming_v2_run_status",
        "run_id": run_id,
        "phase": "Diagnose",
        "status": run_state,
        "exit_code": 0 if run_state == "complete" else None,
        "worker_pid": os.getpid(),
    }).encode("utf-8")
    status_path.write_bytes(status_bytes)
    run_log = logs / "run.log"
    stderr_log = logs / "stderr.log"
    run_log.write_text("must remain\n", encoding="utf-8")
    stderr_log.write_text("must remain\n", encoding="utf-8")

    result = _run_script(
        WORKER,
        "-Phase",
        "Diagnose",
        "-RunId",
        run_id,
        "-ArtifactRoot",
        artifact_root,
        "-ResumeRun",
    )

    assert result.returncode != 0
    assert "resume" in result.stderr.lower()
    assert status_path.read_bytes() == status_bytes
    assert run_log.read_text(encoding="utf-8") == "must remain\n"
    assert stderr_log.read_text(encoding="utf-8") == "must remain\n"
    assert not (run_dir / "smoke_artifact.json").exists()


def test_worker_refuses_competing_worker_lock_without_mutating_run(tmp_path: Path) -> None:
    artifact_root = tmp_path / "runs"
    run_id = "locked_resume"
    run_dir = artifact_root / run_id
    logs = run_dir / "logs"
    logs.mkdir(parents=True)
    status_path = run_dir / "run_status.json"
    status_bytes = json.dumps({
        "schema": "fly_looming_v2_run_status",
        "run_id": run_id,
        "phase": "Diagnose",
        "status": "failed",
        "exit_code": 1,
        "worker_pid": None,
    }).encode("utf-8")
    status_path.write_bytes(status_bytes)
    run_log = logs / "run.log"
    stderr_log = logs / "stderr.log"
    run_log.write_text("prior run log\n", encoding="utf-8")
    stderr_log.write_text("prior stderr\n", encoding="utf-8")
    lock_path = run_dir / "worker.lock"
    lock_path.write_text("", encoding="utf-8")
    ready_path = tmp_path / "lock-ready.txt"
    lock_holder_script = tmp_path / "hold_worker_lock.ps1"
    lock_holder_script.write_text(
        "param([string]$LockPath, [string]$ReadyPath)\n"
        "$lock = [System.IO.File]::Open($LockPath, [System.IO.FileMode]::OpenOrCreate, "
        "[System.IO.FileAccess]::ReadWrite, [System.IO.FileShare]::None)\n"
        "[System.IO.File]::WriteAllText($ReadyPath, 'ready')\n"
        "Start-Sleep -Seconds 15\n",
        encoding="utf-8",
    )
    holder = subprocess.Popen(
        [
            _pwsh(),
            "-NoLogo",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(lock_holder_script),
            str(lock_path),
            str(ready_path),
        ],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not ready_path.is_file():
            if holder.poll() is not None:
                pytest.fail("worker-lock holder exited before acquiring the exclusive lock")
            time.sleep(0.05)
        assert ready_path.is_file(), "worker-lock holder did not acquire the exclusive lock"

        result = _run_script(
            WORKER,
            "-Phase",
            "Diagnose",
            "-RunId",
            run_id,
            "-ArtifactRoot",
            artifact_root,
            "-ResumeRun",
        )
    finally:
        holder.terminate()
        holder.wait(timeout=5)

    assert result.returncode != 0
    assert "lock" in result.stderr.lower() or "lock" in result.stdout.lower()
    assert status_path.read_bytes() == status_bytes
    assert run_log.read_text(encoding="utf-8") == "prior run log\n"
    assert stderr_log.read_text(encoding="utf-8") == "prior stderr\n"
    assert not (run_dir / "smoke_artifact.json").exists()
