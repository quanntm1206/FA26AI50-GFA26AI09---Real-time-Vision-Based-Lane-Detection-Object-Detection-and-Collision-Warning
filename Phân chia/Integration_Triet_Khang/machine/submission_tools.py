"""Assemble gate-ready submission folders (stdlib only).

  make     --machine machine_2_medium --results <work>/results --env-json <gate_env.json> --out <work>/handoff_<id> --author NAME
           -> one machine's submission (its assigned models only; smoke results are never included)
  merge    --inputs <handoff_m1> <handoff_m2> <handoff_m3> --env-json <gate_env.json> --out <triet_run> --author NAME
           -> role 'triet' folder with all detection/segmentation results; Triết then adds tracking/, tracks/, latency/
  manifest --dir <folder> --role triet --author NAME   (re)write manifest.json after adding files
Never overwrites an existing output folder.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
ASSIGNMENT = json.loads((PACKAGE / "protocol" / "machine_assignment_v1.json").read_text(encoding="utf-8"))["machines"]
SEG_MODELS = ("yolo11s-seg", "yolov8s-seg")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git_rev() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PACKAGE, capture_output=True, text=True, check=True).stdout.strip()
        return out or "0000000"
    except (OSError, subprocess.CalledProcessError):
        return "0000000"


def write_manifest(folder: Path, role: str, author: str, external: dict | None = None) -> Path:
    old = folder / "manifest.json"
    if old.is_file() and external is None:
        external = json.loads(old.read_text(encoding="utf-8")).get("external_files", {})
    files = {p.relative_to(folder).as_posix(): sha256(p) for p in sorted(folder.rglob("*")) if p.is_file() and p.name != "manifest.json"}
    man = {"schema": "handoff-submission-v1", "role": role, "run_id": folder.name, "created_utc": datetime.now(timezone.utc).isoformat(),
           "author": author, "git_revision": git_rev(), "files": files, "external_files": external or {}}
    old.write_text(json.dumps(man, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return old


def _resolve_tracking_dir(machine: str, tracking: Path | None) -> Path | None:
    """Prefer tracking_v2_<machine> next to a legacy tracking_<machine> path when present."""
    if tracking is None:
        return None
    tracking = Path(tracking)
    v2 = tracking.parent / f"tracking_v2_{machine}"
    if (v2 / "tracking_metrics.json").is_file():
        return v2
    return tracking


def _copy_tracking(out: Path, tracking: Path | None, tracks: Path | None) -> None:
    """tracking/: tracking_metrics.json + <tracker>.yaml; tracks/<model>/track_frames.jsonl only."""
    if tracking and (tracking / "tracking_metrics.json").is_file():
        (out / "tracking").mkdir()
        shutil.copyfile(tracking / "tracking_metrics.json", out / "tracking" / "tracking_metrics.json")
        meta = json.loads((tracking / "tracking_metrics.json").read_text(encoding="utf-8"))
        tracker = meta.get("tracker", "bytetrack")
        yaml_name = f"{tracker}.yaml"
        src = tracking / yaml_name
        if not src.is_file():
            src = tracking / "bytetrack.yaml"
            yaml_name = "bytetrack.yaml"
        if src.is_file():
            shutil.copyfile(src, out / "tracking" / yaml_name)
    if tracks and tracks.is_dir():
        for f in sorted(tracks.glob("*/track_frames.jsonl")):
            (out / "tracks" / f.parent.name).mkdir(parents=True)
            shutil.copyfile(f, out / "tracks" / f.parent.name / f.name)


def make(machine: str, results: Path, env_json: Path, out: Path, author: str,
         tracking: Path | None = None, tracks: Path | None = None) -> Path:
    if machine not in ASSIGNMENT or not ASSIGNMENT[machine]["train"]:
        raise SystemExit(f"{machine} has no training assignment")
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    (out / "env").mkdir(parents=True)
    shutil.copyfile(env_json, out / "env" / "gate_env.json")
    external, found = {}, []
    for model in ASSIGNMENT[machine]["train"]:
        src = results / f"result_{model}_seed17.json"
        if not src.is_file():
            continue
        r = json.loads(src.read_text(encoding="utf-8"))
        if r.get("smoke"):
            continue
        sub = "segmentation" if model in SEG_MODELS else ("vehicle_type" if "-cls" in model else "detection")
        (out / sub).mkdir(exist_ok=True)
        shutil.copyfile(src, out / sub / src.name)
        external[f"{model} best.pt"] = {"path": r["best_pt"]["path"], "sha256": r["best_pt"]["sha256"]}
        found.append(model)
    tracking = _resolve_tracking_dir(machine, tracking)
    if tracking is not None and tracks is None:
        cand = tracking / "tracks"
        if cand.is_dir():
            tracks = cand
    _copy_tracking(out, tracking, tracks)
    write_manifest(out, machine, author, external)
    print(f"submission {out} models={found} (missing: {[m for m in ASSIGNMENT[machine]['train'] if m not in found]})")
    return out


def merge(inputs: list[Path], env_json: Path, out: Path, author: str) -> Path:
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    (out / "env" / "machines").mkdir(parents=True)
    shutil.copyfile(env_json, out / "env" / "gate_env.json")
    external = {}
    for d in inputs:
        man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        if man["role"] not in ASSIGNMENT:
            raise SystemExit(f"{d} is not a machine submission (role {man['role']})")
        for rel, h in man["files"].items():
            src = d / rel
            if sha256(src) != h:
                raise SystemExit(f"{d}: {rel} does not match its manifest")
            if rel == "env/gate_env.json":
                shutil.copyfile(src, out / "env" / "machines" / f"{man['role']}.json")
                continue
            dst = out / rel
            if dst.exists():
                raise SystemExit(f"duplicate file across machine submissions: {rel}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
        external.update(man.get("external_files", {}))
    write_manifest(out, "triet", author, external)
    print(f"merged {len(inputs)} machine submissions -> {out}; add tracking/, tracks/, latency/ then run: manifest --dir {out} --role triet")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--machine", required=True, choices=sorted(ASSIGNMENT))
    for k in ("--results", "--env-json", "--out"):
        m.add_argument(k, type=Path, required=True)
    m.add_argument("--author", required=True)
    m.add_argument("--tracking", type=Path, help="dir with tracking_metrics.json + bytetrack.yaml (machine_3_heavy)")
    m.add_argument("--tracks", type=Path, help="dir with <model>/track_frames.jsonl (machine_3_heavy)")
    g = sub.add_parser("merge")
    g.add_argument("--inputs", type=Path, nargs="+", required=True)
    g.add_argument("--env-json", type=Path, required=True)
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("--author", required=True)
    f = sub.add_parser("manifest")
    f.add_argument("--dir", type=Path, required=True)
    f.add_argument("--role", required=True)
    f.add_argument("--author", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "make":
        make(a.machine, a.results, a.env_json, a.out, a.author, a.tracking, a.tracks)
    elif a.cmd == "merge":
        merge(a.inputs, a.env_json, a.out, a.author)
    else:
        print(write_manifest(a.dir, a.role, a.author))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
