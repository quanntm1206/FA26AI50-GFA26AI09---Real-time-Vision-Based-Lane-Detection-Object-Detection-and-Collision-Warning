"""Machine prerequisites BEFORE anything is installed (stdlib only, any Python >= 3.8).

Usage: python preflight.py --work-dir <dir> [--det-zip ZIP] [--seg-zip ZIP] [--kitti DIR]
Exit 0 = all required checks PASS. Every FAIL line says how to fix it. The runners call this first.
Sources of the numbers:
  NVIDIA driver for CUDA 12.8: Windows >= 570.65, Linux >= 570.26 (CUDA Toolkit release notes, table "Corresponding
  Driver Versions", checked 2026-10-03); torch 2.11.0+cu128 wheels exist for cp311 win_amd64 / manylinux x86_64.
"""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
MIN_DRIVER = {"Windows": (570, 65), "Linux": (570, 26)}
DISK_GB = {"machine_1_light": 30, "machine_2_medium": 36, "machine_3_heavy": 40, None: 30}


def _run(cmd: list[str]) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=True).stdout.strip()


def check_driver():
    exe = shutil.which("nvidia-smi")
    if not exe:
        return False, "nvidia-smi not found: install the NVIDIA driver (>= 570.65 Windows / >= 570.26 Linux) and reboot"
    out = _run([exe, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits"]).splitlines()[0]
    name, ver, mem = [x.strip() for x in out.split(",")]
    need = MIN_DRIVER.get(platform.system(), (570, 26))
    have = tuple(int(x) for x in ver.split(".")[:2])
    ok = have >= need and float(mem) >= 7800
    return ok, f"{name}, driver {ver} (need >= {need[0]}.{need[1]:02d}), VRAM {mem} MiB (need >= ~8 GB)"


def check_python311():
    cands = [["py", "-3.11"]] if platform.system() == "Windows" else [["python3.11"]]
    for c in cands:
        if shutil.which(c[0]):
            try:
                v = _run(c + ["-c", "import sys;print(sys.version.split()[0])"])
                if v.startswith("3.11."):
                    return True, f"Python {v} via {' '.join(c)}"
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
                pass
    fix = ("winget install -e --id Python.Python.3.11   (or python.org installer, tick 'py launcher')" if platform.system() == "Windows"
           else "sudo apt install python3.11 python3.11-venv   (or deadsnakes PPA / pyenv)")
    return False, f"Python 3.11 not found -> {fix}"


def check_disk(work: Path, machine: str | None):
    work.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(work).free / 1024 ** 3
    need = DISK_GB.get(machine, 30)
    return free >= need, f"{free:.0f} GB free at {work} (need >= {need} GB: venv ~6, det pack zip+extract ~10, seg ~3, runs)"


def check_git():
    exe = shutil.which("git")
    return bool(exe), (_run([exe, "--version"]) if exe else "git not found -> install Git (to clone/pull the machine branch)")


def check_internet():
    bad = []
    for url in ("https://pypi.org/simple/ultralytics/", "https://download.pytorch.org/whl/cu128/torch/",
                "https://github.com/ultralytics/assets/releases"):
        try:
            urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=20)
        except Exception as exc:  # noqa: BLE001 - report any network failure
            bad.append(f"{url} ({type(exc).__name__})")
    return not bad, "pypi, download.pytorch.org, github reachable" if not bad else f"unreachable: {bad}"


def check_zip(z: Path):
    side = z.with_suffix(".zip.sha256.json")
    if not z.is_file():
        return False, f"{z} missing - copy the dataset zip to this machine"
    if not side.is_file():
        return False, f"{side.name} missing - copy it next to the zip"
    reg = json.loads((PKG / "protocol" / "dataset_registry_v1.json").read_text(encoding="utf-8"))["packs"].get(z.stem)
    if reg is None:
        return False, f"{z.name} is not a registered pack"
    want = json.loads(side.read_text(encoding="utf-8"))["sha256"]
    if reg["sha256"] != "PENDING_PACK_BUILD" and want != reg["sha256"]:
        return False, f"{side.name} sha != protocol/dataset_registry_v1.json - wrong or outdated pack"
    return True, f"{z.name} {z.stat().st_size / 1e9:.2f} GB (+ sha256.json); full hash is checked by setup_pack.py"


def check_kitti(d: Path):
    lab, img = d / "training" / "label_02", d / "training" / "image_02"
    n = len(list(lab.glob("*.txt"))) if lab.is_dir() else 0
    return (n == 21 and img.is_dir()), f"KITTI Tracking training: {n}/21 label files at {d}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--det-zip", type=Path)
    ap.add_argument("--seg-zip", type=Path)
    ap.add_argument("--kitti", type=Path)
    a = ap.parse_args(argv)
    tm = PKG / "machine" / "THIS_MACHINE.json"
    machine = json.loads(tm.read_text(encoding="utf-8")).get("machine") if tm.is_file() else None
    checks = {"nvidia_driver_vram": check_driver, "python_3_11": check_python311, "disk_space": lambda: check_disk(a.work_dir, machine),
              "git": check_git, "internet": check_internet}
    if a.det_zip:
        checks["det_pack"] = lambda: check_zip(a.det_zip)
    if a.seg_zip:
        checks["seg_pack"] = lambda: check_zip(a.seg_zip)
    if a.kitti:
        checks["kitti_tracking"] = lambda: check_kitti(a.kitti)
    failed = 0
    print(f"machine: {machine}  os: {platform.system()} {platform.release()}  python running preflight: {sys.version.split()[0]}")
    for name, fn in checks.items():
        try:
            ok, msg = fn()
        except Exception as exc:  # noqa: BLE001
            ok, msg = False, f"{type(exc).__name__}: {exc}"
        failed += not ok
        print(f"{name:20s} {'PASS' if ok else 'FAIL'}  {msg}")
    print("PREFLIGHT", "PASS" if not failed else f"FAIL ({failed})")
    return 0 if not failed else 2


if __name__ == "__main__":
    raise SystemExit(main())
