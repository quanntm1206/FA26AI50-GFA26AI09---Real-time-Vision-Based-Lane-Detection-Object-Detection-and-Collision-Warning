"""One-click Windows launcher for the ADAS PC live app (research prototype)."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path
from typing import Any

APP_TITLE = "ADAS Prototype (research, not a safety system)"


def win_to_wsl_path(path_win: str) -> str:
    """Map <DRIVE>:/... to /mnt/<drive>/... ; otherwise return as-is."""
    p = path_win.replace("\\", "/").rstrip("/")
    if len(p) >= 2 and p[1] == ":" and p[0].isalpha():
        return f"/mnt/{p[0].lower()}{p[2:]}"
    return path_win


# Machine-specific values belong in launcher_config.json (next to the exe or this script).
# Without one, the repo is this checkout and demo data live under ADAS_DEMO_HOME (default ~/adas_demo).
DEFAULT_REPO_WIN = os.environ.get("ADAS_REPO_WIN") or Path(__file__).resolve().parents[2].as_posix()
DEFAULT_REPO_WSL = win_to_wsl_path(DEFAULT_REPO_WIN)
DEMO_HOME = Path(os.environ.get("ADAS_DEMO_HOME") or (Path.home() / "adas_demo")).as_posix()
_SDK = os.environ.get("ANDROID_HOME") or os.environ.get("ANDROID_SDK_ROOT")
DEFAULT_CONFIG: dict[str, Any] = {
    "repo_wsl": DEFAULT_REPO_WSL,
    "repo_win": DEFAULT_REPO_WIN,
    "wsl_distro": os.environ.get("ADAS_WSL_DISTRO", "Ubuntu"),
    "health_url": "http://127.0.0.1:8765/api/health",
    "dashboard_url": "http://127.0.0.1:8765/",
    "health_timeout_s": 180,
    "stop_timeout_s": 30,
    "recordings_dir": f"{DEMO_HOME}/sessions",
    "log_dir": f"{DEMO_HOME}/logs",
    "demo_video": f"{DEMO_HOME}/clips/a73_084053_t210_180s.mp4",
    "demo_session_dir": f"{DEMO_HOME}/clips/a73_084053_t210",
    "demo_host": "127.0.0.1",
    "demo_port": 5600,
    "demo_fps": 15,
    "demo_duration_s": 60,
    "adb_candidates": [f"{_SDK}/platform-tools/adb.exe"] if _SDK else [],
}


def app_dir() -> Path:
    """Directory that holds launcher_config.json (next to exe or this script)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def config_path(base: Path | None = None) -> Path:
    return (base or app_dir()) / "launcher_config.json"


def wsl_to_win_path(repo_wsl: str) -> str:
    """Map /mnt/<drive>/... to <DRIVE>:/... ; otherwise return as-is."""
    p = repo_wsl.replace("\\", "/").rstrip("/")
    # /mnt/e/foo -> drive letter at index 5, slash at index 6
    if p.startswith("/mnt/") and len(p) >= 7 and p[6] == "/":
        drive = p[5].upper()
        rest = p[7:].lstrip("/")
        return f"{drive}:/{rest}" if rest else f"{drive}:/"
    return repo_wsl


def load_config(path: Path | None = None) -> dict[str, Any]:
    """Load config JSON and merge over defaults. Missing file -> defaults only."""
    cfg = dict(DEFAULT_CONFIG)
    p = path or config_path()
    file_keys: set[str] = set()
    if p.is_file():
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"config root must be an object: {p}")
        file_keys = set(data.keys())
        cfg.update(data)
    # Derive Windows repo when omitted, or when repo_wsl overridden without repo_win.
    if "repo_win" not in file_keys or not cfg.get("repo_win"):
        cfg["repo_win"] = wsl_to_win_path(str(cfg.get("repo_wsl") or DEFAULT_REPO_WSL))
    return cfg


def build_start_cmd(cfg: dict[str, Any]) -> list[str]:
    repo = str(cfg.get("repo_wsl") or DEFAULT_REPO_WSL).rstrip("/")
    script = f"{repo}/scripts/app/run_live_khang.sh"
    distro = str(cfg.get("wsl_distro") or DEFAULT_CONFIG["wsl_distro"])
    # run via bash: the script may lack the exec bit on /mnt/e (DrvFs)
    return ["wsl.exe", "-d", distro, "-e", "bash", "-lc", f"bash '{script}'"]


def build_stop_cmd(cfg: dict[str, Any]) -> list[str]:
    distro = str(cfg.get("wsl_distro") or DEFAULT_CONFIG["wsl_distro"])
    return [
        "wsl.exe",
        "-d",
        distro,
        "-e",
        "bash",
        "-lc",
        "pkill -INT -f adas_baselines.app.live_server",
    ]


def build_demo_cmd(
    cfg: dict[str, Any],
    *,
    python: str | None = None,
) -> list[str]:
    repo_win = Path(str(cfg.get("repo_win") or wsl_to_win_path(str(cfg["repo_wsl"]))))
    phone_sim = repo_win / "tools" / "phone_sim.py"
    # frozen exe: sys.executable is the launcher itself -> use the configured interpreter
    py = python or str(cfg.get("python_exe") or ("python" if getattr(sys, "frozen", False) else sys.executable))
    cmd = [
        py,
        str(phone_sim),
        "--video",
        str(cfg["demo_video"]),
        "--session-dir",
        str(cfg["demo_session_dir"]),
        "--host",
        str(cfg.get("demo_host") or "127.0.0.1"),
        "--port",
        str(int(cfg.get("demo_port") or 5600)),
    ]
    if cfg.get("demo_fps") is not None:
        cmd += ["--fps", str(cfg["demo_fps"])]
    if cfg.get("demo_duration_s") is not None:
        cmd += ["--duration-s", str(cfg["demo_duration_s"])]
    return cmd


def build_edge_cmd(dashboard_url: str) -> list[str]:
    return ["msedge", f"--app={dashboard_url}"]


def build_adb_reverse_cmd(adb: str) -> list[str]:
    return [adb, "reverse", "tcp:5600", "tcp:5600"]


def build_adb_forward_cmd(adb: str) -> list[str]:
    return [adb, "forward", "tcp:5601", "tcp:5601"]


def find_adb(cfg: dict[str, Any] | None = None) -> str | None:
    cfg = cfg or {}
    for candidate in cfg.get("adb_candidates") or DEFAULT_CONFIG["adb_candidates"]:
        p = Path(candidate)
        if p.is_file():
            return str(p)
    which = shutil.which("adb")
    return which


def local_ipv4_addresses() -> list[str]:
    """Best-effort non-loopback IPv4 list for Wi-Fi phone connection hint."""
    found: list[str] = []
    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith("127.") and ip not in found:
                found.append(ip)
    except OSError:
        pass
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127.") and ip not in found:
                found.insert(0, ip)
        finally:
            s.close()
    except OSError:
        pass
    return found


def phone_instructions(cfg: dict[str, Any], ipv4: list[str] | None = None) -> str:
    ips = ipv4 if ipv4 is not None else local_ipv4_addresses()
    ip_list = ", ".join(f"{ip}:5600" for ip in ips) if ips else "<PC IPv4>:5600"
    return (
        "Phone connection\n"
        "USB: adb reverse tcp:5600 tcp:5600 "
        "(button runs it if adb found under ANDROID_HOME, in launcher_config.json or on PATH)\n"
        f"Wi-Fi: {ip_list}\n"
        "PC->phone mode: adb forward tcp:5601 tcp:5601"
    )


def health_ok(url: str, timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            body = resp.read()
            if resp.status != 200:
                return False
            data = json.loads(body.decode("utf-8"))
            return bool(data.get("ok"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError, OSError):
        return False


def wait_for_health(url: str, timeout_s: float, poll_s: float = 1.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if health_ok(url):
            return True
        time.sleep(poll_s)
    return False


def open_dashboard(cfg: dict[str, Any]) -> str:
    """Open Edge app mode; fall back to default browser. Returns method used."""
    url = str(cfg.get("dashboard_url") or DEFAULT_CONFIG["dashboard_url"])
    edge = shutil.which("msedge") or shutil.which("msedge.exe")
    if edge is None:
        for candidate in (
            os.path.expandvars(r"%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe"),
            os.path.expandvars(r"%ProgramFiles%\Microsoft\Edge\Application\msedge.exe"),
        ):
            if candidate and Path(candidate).is_file():
                edge = candidate
                break
    if edge:
        subprocess.Popen([edge, f"--app={url}"], close_fds=True)
        return "msedge"
    webbrowser.open(url)
    return "default_browser"


def open_recordings(cfg: dict[str, Any]) -> None:
    path = Path(str(cfg.get("recordings_dir") or DEFAULT_CONFIG["recordings_dir"]))
    path.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        os.startfile(str(path))  # type: ignore[attr-defined]
    else:
        subprocess.Popen(["xdg-open", str(path)])



def selftest(cfg: dict[str, Any] | None = None) -> int:
    cfg = cfg or load_config()
    adb = find_adb(cfg) or "adb"
    lines = [
        "ADAS launcher selftest (commands only; nothing started)",
        f"config: {config_path()}",
        f"start: {build_start_cmd(cfg)}",
        f"stop: {build_stop_cmd(cfg)}",
        f"demo: {build_demo_cmd(cfg)}",
        f"edge: {build_edge_cmd(str(cfg.get('dashboard_url') or DEFAULT_CONFIG['dashboard_url']))}",
        f"adb_reverse: {build_adb_reverse_cmd(adb)}",
        f"adb_forward: {build_adb_forward_cmd(adb)}",
        f"health_url: {cfg.get('health_url')}",
        f"recordings_dir: {cfg.get('recordings_dir')}",
        phone_instructions(cfg),
    ]
    print("\n".join(lines))
    return 0


class LauncherApp:
    def __init__(self, cfg: dict[str, Any]) -> None:
        import tkinter as tk
        from tkinter import messagebox, scrolledtext

        self.cfg = cfg
        self._proc: subprocess.Popen[str] | None = None
        self._log_fp = None
        self._busy = False

        self.tk = tk
        self.messagebox = messagebox
        self.root = tk.Tk()
        self.root.title(APP_TITLE)
        self.root.geometry("640x420")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self.status_var = tk.StringVar(value="Idle")
        tk.Label(self.root, text=APP_TITLE, font=("Segoe UI", 11, "bold")).pack(pady=(10, 4))
        tk.Label(self.root, textvariable=self.status_var, anchor="w").pack(fill="x", padx=12)

        btn_row = tk.Frame(self.root)
        btn_row.pack(pady=8)
        for text, cmd in (
            ("Start", self.start),
            ("Stop", self.stop),
            ("Open dashboard", self.open_dash),
            ("Open recordings", self.open_recs),
            ("Run demo clip", self.run_demo),
            ("ADB reverse", self.run_adb_reverse),
        ):
            tk.Button(btn_row, text=text, command=cmd, width=14).pack(side="left", padx=3)

        instr = scrolledtext.ScrolledText(self.root, height=10, wrap="word")
        instr.pack(fill="both", expand=True, padx=12, pady=(4, 12))
        instr.insert("1.0", phone_instructions(cfg))
        instr.configure(state="disabled")
        self._instr = instr

    def _set_status(self, text: str) -> None:
        self.status_var.set(text)
        self.root.update_idletasks()

    def start(self) -> None:
        if self._busy:
            return
        if self._proc is not None and self._proc.poll() is None:
            self._set_status("Already running")
            return
        self._busy = True
        threading.Thread(target=self._start_worker, daemon=True).start()

    def _start_worker(self) -> None:
        try:
            log_dir = Path(str(self.cfg.get("log_dir") or DEFAULT_CONFIG["log_dir"]))
            log_dir.mkdir(parents=True, exist_ok=True)
            log_path = log_dir / "live_server_launcher.log"
            self._log_fp = open(log_path, "a", encoding="utf-8", errors="replace")
            cmd = build_start_cmd(self.cfg)
            self.root.after(0, lambda: self._set_status(f"Starting... log={log_path}"))
            self._proc = subprocess.Popen(
                cmd,
                stdout=self._log_fp,
                stderr=subprocess.STDOUT,
                text=True,
            )
            url = str(self.cfg.get("health_url") or DEFAULT_CONFIG["health_url"])
            timeout = float(self.cfg.get("health_timeout_s") or 180)
            self.root.after(0, lambda: self._set_status(f"Waiting for health ({timeout:.0f}s)..."))
            ok = wait_for_health(url, timeout_s=timeout)
            if not ok:
                self.root.after(0, lambda: self._set_status("Health check timed out"))
                return
            method = open_dashboard(self.cfg)
            self.root.after(0, lambda: self._set_status(f"Running (dashboard via {method})"))
        except Exception as exc:  # noqa: BLE001 — surface to UI
            self.root.after(0, lambda e=exc: self._set_status(f"Start failed: {e}"))
        finally:
            self._busy = False

    def stop(self) -> None:
        threading.Thread(target=self._stop_worker, daemon=True).start()

    def _stop_worker(self) -> None:
        try:
            self.root.after(0, lambda: self._set_status("Stopping..."))
            cmd = build_stop_cmd(self.cfg)
            subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            deadline = time.monotonic() + float(self.cfg.get("stop_timeout_s") or 30)
            while time.monotonic() < deadline:
                if self._proc is None or self._proc.poll() is not None:
                    break
                time.sleep(0.5)
            if self._proc is not None and self._proc.poll() is None:
                self._proc.terminate()
            self._close_log()
            self._proc = None
            self.root.after(0, lambda: self._set_status("Stopped"))
        except Exception as exc:  # noqa: BLE001
            self.root.after(0, lambda e=exc: self._set_status(f"Stop failed: {e}"))

    def _close_log(self) -> None:
        if self._log_fp is not None:
            try:
                self._log_fp.close()
            except OSError:
                pass
            self._log_fp = None

    def open_dash(self) -> None:
        method = open_dashboard(self.cfg)
        self._set_status(f"Opened dashboard ({method})")

    def open_recs(self) -> None:
        open_recordings(self.cfg)
        self._set_status(f"Opened {self.cfg.get('recordings_dir')}")

    def run_demo(self) -> None:
        cmd = build_demo_cmd(self.cfg)
        try:
            subprocess.Popen(cmd, close_fds=True)
            self._set_status("Demo clip started")
        except Exception as exc:  # noqa: BLE001
            self.messagebox.showerror(APP_TITLE, f"Demo failed: {exc}")
            self._set_status(f"Demo failed: {exc}")

    def run_adb_reverse(self) -> None:
        adb = find_adb(self.cfg)
        if not adb:
            self.messagebox.showwarning(
                APP_TITLE,
                "adb not found under ANDROID_HOME, in launcher_config.json or on PATH",
            )
            self._set_status("adb not found")
            return
        cmd = build_adb_reverse_cmd(adb)
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            msg = (proc.stdout or proc.stderr or "").strip() or f"exit {proc.returncode}"
            self._set_status(f"adb reverse: {msg}")
        except Exception as exc:  # noqa: BLE001
            self._set_status(f"adb reverse failed: {exc}")

    def _on_close(self) -> None:
        self._stop_worker()
        self._close_log()
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=APP_TITLE)
    ap.add_argument(
        "--selftest",
        action="store_true",
        help="Print start/stop/demo/adb commands and exit",
    )
    ap.add_argument("--config", type=Path, default=None, help="Path to launcher_config.json")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if args.selftest:
        return selftest(cfg)
    LauncherApp(cfg).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
