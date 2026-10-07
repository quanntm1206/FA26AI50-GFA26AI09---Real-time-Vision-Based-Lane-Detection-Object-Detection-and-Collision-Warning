"""Build the handoff role-khang submission from the final runtime runs, size prior, CARLA eval and env report.

Usage: python scripts/build_submission.py --tag final --gate-env D:/adas_work/gate_env_<stamp>.json
"""
from __future__ import annotations

import argparse
import glob
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from geodepth.config import PROJECT_ROOT, load_yaml, paths
from geodepth.integration.submission import build_manifest, merge_track_rows
from geodepth.io import new_run_dir, read_jsonl, run_path, update_runs, write_json, write_jsonl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="final")
    ap.add_argument("--gate-env", required=True)
    args = ap.parse_args()
    seqs = load_yaml(PROJECT_ROOT / "configs" / "data" / "kitti_tracking.yaml")["submission_sequences"]
    sub = new_run_dir(paths()["outputs"], "submission_khang")
    (sub / "depth" / "maps").mkdir(parents=True)
    (sub / "fusion").mkdir()
    (sub / "env").mkdir()
    risk, depth_rows = {}, []
    for seq in seqs:
        run = Path(sorted(glob.glob(str(paths()["outputs"] / f"*_par_{seq}_{args.tag}")))[-1])
        risk[seq] = read_jsonl(run / "runtime" / "parallel" / "track_range_risk.jsonl")
        for r in read_jsonl(run / "hook" / "depth_frames.jsonl"):  # sequences run one after another: monotonic ts
            shutil.copy(run / "hook" / "maps" / Path(r["depth"]["path"]).name, sub / "depth" / "maps")
            r["depth"]["path"] = f"maps/{Path(r['depth']['path']).name}"
            depth_rows.append(r)
    write_jsonl(sub / "depth" / "depth_frames.jsonl", depth_rows)
    write_jsonl(sub / "fusion" / "track_range_risk.jsonl", merge_track_rows(risk))
    shutil.copy(run_path("size_prior_v1") / "size_prior_v1.json", sub / "fusion" / "size_prior_v1.json")
    shutil.copy(run_path("carla_eval") / "distance_eval.json", sub / "fusion" / "distance_eval.json")
    shutil.copy(args.gate_env, sub / "env" / "gate_env.json")
    rev = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
    manifest = build_manifest(sub, run_id=sub.name, author="Khang", git_revision=rev,
                              created_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    write_json(sub / "manifest.json", manifest)
    update_runs(PROJECT_ROOT / "configs" / "runs.yaml", "submission_khang", sub)
    print(sub, len(manifest["files"]), "files")


if __name__ == "__main__":
    main()
