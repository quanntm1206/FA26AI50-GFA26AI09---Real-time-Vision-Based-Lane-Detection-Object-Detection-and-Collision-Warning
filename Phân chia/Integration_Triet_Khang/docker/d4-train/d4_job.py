"""D4 container entrypoint (Drop 1). Runs inside the image, not on the host.

  python d4_job.py preflight --inputs /in/inputs.sha256.json --out /out
  python d4_job.py setup-bdd --zip /in/bdd100k_det_yolo_v2.zip --work /data
  python d4_job.py smoke --parent /in/d1_rfs_best.pt --data /data/bdd100k_det_yolo/data_container.yaml --out /out/smoke
  python d4_job.py setup-pack --jobs /repo/Phân chia/Integration_Triet_Khang/docker/d4-train/jobs.json --machine m2_friend --in /in --work /data
  python d4_job.py run --job <id> --jobs /repo/Phân chia/Integration_Triet_Khang/docker/d4-train/jobs.json --pack /data/d4_pack --bdd /data/bdd100k_det_yolo

`inputs.sha256.json` shape: {"files": {"<name under the same directory>": "<sha256 hex>"}}.
`train_job` calls `machine/exp/train_d4.py` when ``paths`` include pack and bdd.
Without those keys it still raises NotImplementedError so the Drop 1 hook test stays valid.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

PKG = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
ULTRALYTICS_PIN = "8.4.171"
DISK_GB = 40
SMOKE_BATCH = 16
SMOKE_BATCH_OOM = 8


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rewrite_data_yaml_path(text: str, container_path: str) -> str:
    """Replace the first top-level `path:` line. Other lines are unchanged."""
    newline = "\r\n" if "\r\n" in text else "\n"
    ends = text.endswith(("\n", "\r\n"))
    out: list[str] = []
    replaced = False
    for line in text.splitlines():
        if not replaced and line.startswith("path:"):
            out.append(f"path: {container_path}")
            replaced = True
        else:
            out.append(line)
    if not replaced:
        raise ValueError("data.yaml has no top-level path: key")
    body = newline.join(out)
    return body + newline if ends else body


def _machine_sys_path() -> None:
    entry = str(PKG / "machine")
    if entry not in sys.path:
        sys.path.insert(0, entry)


FALLBACK_PACK_ZIP = "d4_pack_blurred.zip"


def load_jobs(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def machine_pack_name(doc: dict, machine: str) -> str:
    """Zip name from ``machines.<machine>.pack.name``. Fallback only when that pack is unset."""
    machines = doc.get("machines") if isinstance(doc, dict) else None
    entry = machines.get(machine) if isinstance(machines, dict) else None
    pack = entry.get("pack") if isinstance(entry, dict) else None
    if isinstance(pack, dict):
        name = pack.get("name")
        if isinstance(name, str) and name.strip():
            return name.strip()
    return FALLBACK_PACK_ZIP


def resolve_setup_pack_zip(
    zip_path: Path | None,
    jobs_path: Path | None,
    machine: str | None,
    in_dir: Path | None,
) -> Path:
    """Use an explicit zip, or the machine pack named in jobs.json under ``in_dir``."""
    if zip_path is not None:
        return zip_path
    if jobs_path is None or not machine or in_dir is None:
        raise SystemExit("setup-pack needs --zip, or --jobs --machine --in")
    return Path(in_dir) / machine_pack_name(load_jobs(jobs_path), machine)


def find_job(doc: dict, job_id: str) -> dict:
    for job in doc.get("jobs", []):
        if job.get("id") == job_id:
            return job
    raise SystemExit(f"unknown job {job_id} in jobs file")


def _check_line(name: str, ok: bool, detail: str, fix: str) -> str:
    return f"{name} {'PASS' if ok else 'FAIL'}: {detail} | fix: {fix}"


def _load_manifest(path: Path) -> list[tuple[Path, str]]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    files = doc.get("files") if isinstance(doc, dict) else None
    if not isinstance(files, dict) or not files:
        raise ValueError("inputs.sha256.json needs a non-empty files object of name -> sha256")
    base = path.parent
    # value is either the hex digest or {"sha256": hex, ...} (Drive copy of inputs.sha256.json, schema d4-inputs-v1)
    return [(base / name, str(d["sha256"] if isinstance(d, dict) else d).lower()) for name, d in files.items()]


def check_gpu() -> tuple[bool, str, str]:
    fix = "Install the NVIDIA driver >= 570.65, enable the Docker Desktop WSL2 GPU backend, and pass --gpus all. Ask the human before installing."
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        return False, f"torch import failed ({type(exc).__name__}: {exc})", fix
    if not torch.cuda.is_available():
        return False, "torch.cuda.is_available() is false", fix
    name = torch.cuda.get_device_name(0)
    vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    return True, f"{name}, {vram:.1f} GB VRAM", "none"


def check_torch_cu128() -> tuple[bool, str, str]:
    fix = "Rebuild the image so torch comes from https://download.pytorch.org/whl/cu128 (version must end with +cu128)."
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        return False, f"torch import failed ({type(exc).__name__}: {exc})", fix
    version = str(torch.__version__)
    return version.endswith("+cu128"), version, ("none" if version.endswith("+cu128") else fix)


def check_ultralytics() -> tuple[bool, str, str]:
    fix = f"Rebuild the image. requirements-integration.txt pins ultralytics=={ULTRALYTICS_PIN}. Do not pip install another version."
    try:
        import ultralytics
    except Exception as exc:  # noqa: BLE001
        return False, f"ultralytics import failed ({type(exc).__name__}: {exc})", fix
    version = str(ultralytics.__version__)
    return version == ULTRALYTICS_PIN, version, ("none" if version == ULTRALYTICS_PIN else fix)


def check_disk(out: Path, min_gb: float = DISK_GB) -> tuple[bool, str, str]:
    fix = f"Free space on the drive mounted at /out until >= {min_gb:g} GB. If the WSL vhdx is on a full drive, move the Docker disk image to a drive with space."
    if not out.exists():
        return False, f"{out} does not exist", "Mount the host out folder: -v <Work>/out:/out"
    free = shutil.disk_usage(out).free / (1024 ** 3)
    return free >= min_gb, f"{free:.0f} GB free at {out} (need >= {min_gb:g} GB)", ("none" if free >= min_gb else fix)


def check_inputs(manifest: Path) -> tuple[bool, str, str]:
    fix = "Re-download the named file into the same folder as inputs.sha256.json. Do not edit a zip so its hash matches."
    if not manifest.is_file():
        return False, f"missing {manifest}", "Copy inputs.sha256.json into the host in\\ folder (container path /in)."
    try:
        items = _load_manifest(manifest)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        return False, f"{manifest.name}: {exc}", fix
    bad: list[str] = []
    for path, want in items:
        if not path.is_file():
            bad.append(f"missing {path.name}")
            continue
        got = sha256_file(path)
        if got.lower() != want:
            bad.append(f"sha mismatch {path.name}")
    if bad:
        return False, "; ".join(bad), fix
    return True, f"{len(items)} files match {manifest.name}", "none"


def cmd_preflight(inputs: Path, out: Path, min_disk_gb: float = DISK_GB) -> int:
    checks = [
        ("gpu", check_gpu()),
        ("torch", check_torch_cu128()),
        ("ultralytics", check_ultralytics()),
        ("disk", check_disk(out, min_disk_gb)),
        ("inputs", check_inputs(inputs)),
    ]
    ok = all(item[1][0] for item in checks)
    for name, (passed, detail, fix) in checks:
        print(_check_line(name, passed, detail, fix))
    print("PREFLIGHT PASS" if ok else "PREFLIGHT FAIL")
    return 0 if ok else 1


def cmd_setup_bdd(zip_path: Path, work: Path) -> int:
    _machine_sys_path()
    import setup_pack

    data_yaml = setup_pack.setup(zip_path, work)
    root = data_yaml.parent
    text = data_yaml.read_text(encoding="utf-8")
    container = root.resolve().as_posix()
    rewritten = rewrite_data_yaml_path(text, container).replace("\r\n", "\n")
    dest = root / "data_container.yaml"
    dest.write_text(rewritten, encoding="utf-8", newline="\n")
    print(dest.as_posix())
    return 0


def _is_cuda_oom(exc: BaseException) -> bool:
    if type(exc).__name__ == "OutOfMemoryError":
        return True
    text = str(exc).lower()
    return "cuda" in text and "out of memory" in text


def _metrics_dict(trained) -> dict:
    raw = getattr(trained, "results_dict", None)
    if raw is None:
        metrics = getattr(trained, "metrics", None)
        raw = getattr(metrics, "results_dict", None) if metrics is not None else None
    if not isinstance(raw, dict):
        return {}
    out = {}
    for key, value in raw.items():
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            out[str(key)] = float(value)
    return out


def _train_once(parent: Path, data: Path, out: Path, batch: int):
    from ultralytics import YOLO

    return YOLO(str(parent)).train(
        data=str(data),
        epochs=1,
        fraction=0.01,
        imgsz=960,
        batch=batch,
        optimizer="SGD",
        lr0=0.002,
        seed=17,
        deterministic=True,
        workers=4,
        project=str(out),
        name=f"smoke_b{batch}",
        exist_ok=True,
        device=0,
        plots=False,
        verbose=True,
    )


def _pip_freeze_sha256() -> str:
    proc = subprocess.run([sys.executable, "-m", "pip", "freeze"], check=True, capture_output=True, text=True)
    return hashlib.sha256(proc.stdout.encode("utf-8")).hexdigest()


def _git_commit() -> str:
    marker = Path("/repo/GIT_COMMIT")
    if marker.is_file():
        return marker.read_text(encoding="utf-8").strip()
    return "unknown"


def _gpu_name() -> str:
    import torch

    if not torch.cuda.is_available():
        return "cpu"
    return str(torch.cuda.get_device_name(0))


def cmd_smoke(parent: Path, data: Path, out: Path) -> int:
    _machine_sys_path()
    from train_handoff import environment

    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    batch_override = None
    metrics: dict = {}
    ok = False
    error = None
    try:
        try:
            trained = _train_once(parent, data, out, SMOKE_BATCH)
        except Exception as exc:  # noqa: BLE001 - CUDA OOM is raised as several exception types
            if not _is_cuda_oom(exc):
                raise
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass
            batch_override = {"protocol": SMOKE_BATCH, "used": SMOKE_BATCH_OOM, "reason": "CUDA OOM"}
            trained = _train_once(parent, data, out, SMOKE_BATCH_OOM)
        metrics = _metrics_dict(trained)
        ok = True
    except Exception as exc:  # noqa: BLE001 - smoke_result.json must record failure
        error = f"{type(exc).__name__}: {exc}"
        ok = False
    wall = round(time.perf_counter() - t0, 3)
    try:
        env = environment()
    except Exception as exc:  # noqa: BLE001 - still write smoke_result.json
        env = {"error": f"{type(exc).__name__}: {exc}"}
        ok = False
    try:
        pip_sha = _pip_freeze_sha256()
    except Exception as exc:  # noqa: BLE001
        pip_sha = None
        error = error or f"pip freeze {type(exc).__name__}: {exc}"
        ok = False
    try:
        gpu = _gpu_name()
    except Exception as exc:  # noqa: BLE001
        gpu = "unknown"
        error = error or f"gpu {type(exc).__name__}: {exc}"
    result = {
        "schema": "d4-smoke-v1",
        "environment": env,
        "pip_freeze_sha256": pip_sha,
        "gpu": gpu,
        "gpu_name": gpu,
        "git_commit": _git_commit(),
        "parent_sha256": sha256_file(parent) if parent.is_file() else None,
        "wall_s": wall,
        "metrics": metrics,
        "ok": ok,
        "batch_override": batch_override,
    }
    if error:
        result["error"] = error
    dest = out / "smoke_result.json"
    dest.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(dest.as_posix())
    print(f"SMOKE ok={str(ok).lower()} wall_s={wall}")
    return 0 if ok else 1


def _load_train_d4():
    exp = PKG / "machine" / "exp"
    machine = PKG / "machine"
    for entry in (str(exp), str(machine)):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    import train_d4

    return train_d4


def train_job(job: dict, paths: dict) -> None:
    """Train one ready D4 job. Drop 1's direct call (no pack/bdd) still raises NotImplementedError."""
    pack = paths.get("pack")
    bdd = paths.get("bdd")
    if not pack or not bdd:
        raise NotImplementedError(
            f"train_job needs paths pack and bdd (job {job.get('id')}). Got {sorted(paths)}."
        )
    argv = [
        "--job", str(job["id"]),
        "--jobs", str(paths["jobs"]),
        "--pack", str(pack),
        "--bdd", str(bdd),
        "--parent", str(paths["parent"]),
        "--out", str(paths["out"]),
        "--workers", str(paths.get("workers", 4)),
    ]
    if paths.get("resume"):
        argv.append("--resume")
    if paths.get("batch"):
        argv.extend(["--batch", str(paths["batch"])])
    code = _load_train_d4().main(argv)
    if code:
        raise SystemExit(code)


def _extract_pack_zip(zip_path: Path, dest: Path) -> None:
    """Extract into ``dest``. A single wrapping folder is stripped so the pack root is ``dest``."""
    with zipfile.ZipFile(zip_path) as archive:
        infos = [info for info in archive.infolist() if not info.is_dir()]
        names = [info.filename.replace("\\", "/") for info in infos]
        if any(name.startswith("/") or ".." in Path(name).parts for name in names):
            raise SystemExit(f"unsafe path in {zip_path.name}")
        strip = ""
        tops = {name.split("/", 1)[0] for name in names}
        if len(tops) == 1 and names and all("/" in name for name in names):
            strip = next(iter(tops)) + "/"
        dest.mkdir(parents=True)
        for info, name in zip(infos, names):
            rel = name[len(strip):] if strip and name.startswith(strip) else name
            if not rel or rel.endswith("/"):
                continue
            target = dest / rel
            if ".." in target.resolve().relative_to(dest.resolve()).parts:
                raise SystemExit(f"unsafe path in {zip_path.name}: {name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(info))


def cmd_setup_pack(zip_path: Path, work: Path) -> int:
    if not zip_path.is_file():
        raise SystemExit(f"missing {zip_path}")
    side = Path(str(zip_path) + ".sha256.json")
    if not side.is_file():
        raise SystemExit(f"missing {side.name} next to {zip_path.name}")
    want = str(json.loads(side.read_text(encoding="utf-8"))["sha256"]).lower()
    got = sha256_file(zip_path).lower()
    if got != want:
        raise SystemExit(f"SHA-256 mismatch for {zip_path.name}: got {got}, expected {want}")
    dest = Path(work) / "d4_pack"
    marker = dest / ".pack_sha256"
    if dest.exists():
        if marker.is_file() and marker.read_text(encoding="utf-8").strip().lower() == want:
            print(f"already set up: {dest.as_posix()}")
            return 0
        raise SystemExit(f"refusing to overwrite {dest}")
    Path(work).mkdir(parents=True, exist_ok=True)
    _extract_pack_zip(zip_path, dest)
    marker.write_text(want + "\n", encoding="utf-8", newline="\n")
    print(dest.as_posix())
    return 0


def cmd_run(job_id: str, jobs_path: Path, machine_file: Path, paths: dict) -> int:
    if not jobs_path.is_file():
        print(f"missing jobs file: {jobs_path}")
        return 1
    if not machine_file.is_file():
        print(f"missing {machine_file.name}: run make_d4_branch_files.py --machine m1_quan|m2_friend on this branch")
        return 1
    job = find_job(load_jobs(jobs_path), job_id)
    info = json.loads(machine_file.read_text(encoding="utf-8"))
    this_machine = info.get("machine")
    if job.get("machine") != this_machine:
        print(f"refuse job {job_id}: machine {job.get('machine')} != this machine {this_machine} ({machine_file})")
        return 2
    status = job.get("status")
    if status == "pending_data":
        print(f"pending_data job {job_id}: Drop 2 has not marked this job ready. Do not train. Exit 3.")
        return 3
    if status != "ready":
        print(f"job {job_id} status {status!r} is not ready")
        return 1
    want_pack = load_jobs(jobs_path).get("pack_index_sha256")
    if want_pack and paths.get("pack"):
        side = Path(paths["pack"]) / "pack_index.json.sha256.json"
        got_pack = json.loads(side.read_text(encoding="utf-8")).get("sha256", "") if side.is_file() else "missing"
        if str(got_pack).lower() != str(want_pack).lower():
            print(f"refuse job {job_id}: pack index sha {got_pack} != {want_pack} required by {jobs_path.name}. "
                  "Use a new -Work folder and the pack zip named in the jobs file.")
            return 4
    try:
        train_job(job, paths)
    except NotImplementedError as exc:
        print(f"NOT_IMPLEMENTED {exc}")
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    pre = sub.add_parser("preflight")
    pre.add_argument("--inputs", type=Path, required=True)
    pre.add_argument("--out", type=Path, default=Path("/out"))
    pre.add_argument("--min-disk-gb", type=float, default=DISK_GB)

    setup = sub.add_parser("setup-bdd")
    setup.add_argument("--zip", type=Path, required=True, dest="zip_path")
    setup.add_argument("--work", type=Path, required=True)

    smoke = sub.add_parser("smoke")
    smoke.add_argument("--parent", type=Path, required=True)
    smoke.add_argument("--data", type=Path, required=True)
    smoke.add_argument("--out", type=Path, required=True)

    setup_pack = sub.add_parser("setup-pack")
    setup_pack.add_argument("--zip", type=Path, default=None, dest="zip_path")
    setup_pack.add_argument("--jobs", type=Path, default=None)
    setup_pack.add_argument("--machine", default=None)
    setup_pack.add_argument("--in", type=Path, default=None, dest="in_dir")
    setup_pack.add_argument("--work", type=Path, required=True)

    run = sub.add_parser("run")
    run.add_argument("--job", required=True)
    run.add_argument("--jobs", type=Path, required=True)
    run.add_argument("--machine-file", type=Path, default=HERE / "THIS_D4_MACHINE.json")
    run.add_argument("--out", type=Path, default=None)
    run.add_argument("--resume", action="store_true")
    run.add_argument("--parent", type=Path, default=Path("/in/d1_rfs_best.pt"))
    run.add_argument("--data", type=Path, default=Path("/data/bdd100k_det_yolo/data_container.yaml"))
    run.add_argument("--pack", type=Path, default=None)
    run.add_argument("--bdd", type=Path, default=None)
    run.add_argument("--batch", type=int, default=None, help="start batch (recorded in result overrides); default = recipe")

    args = ap.parse_args(argv)
    if args.cmd == "preflight":
        return cmd_preflight(args.inputs, args.out, args.min_disk_gb)
    if args.cmd == "setup-bdd":
        return cmd_setup_bdd(args.zip_path, args.work)
    if args.cmd == "setup-pack":
        return cmd_setup_pack(
            resolve_setup_pack_zip(args.zip_path, args.jobs, args.machine, args.in_dir),
            args.work,
        )
    if args.cmd == "smoke":
        return cmd_smoke(args.parent, args.data, args.out)
    out = args.out if args.out is not None else Path("/out") / "results" / args.job
    paths = {
        "out": str(out),
        "resume": bool(args.resume),
        "parent": str(args.parent),
        "data": str(args.data),
        "jobs": str(args.jobs),
    }
    if args.pack is not None:
        paths["pack"] = str(args.pack)
    if args.bdd is not None:
        paths["bdd"] = str(args.bdd)
    if args.batch is not None:
        paths["batch"] = int(args.batch)
    return cmd_run(args.job, args.jobs, args.machine_file, paths)


if __name__ == "__main__":
    raise SystemExit(main())
