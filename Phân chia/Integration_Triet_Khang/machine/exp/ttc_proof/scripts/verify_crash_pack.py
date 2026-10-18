#!/usr/bin/env python3
"""Verify crash_v2 pack integrity: counts, nonzero bytes, sample sha256."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REQUIRED = (
    "pass1_highway_dev",
    "pass1_highway_test",
    "pass1_ped_dev",
    "pass1_ped_test",
    "fa_test_v2",
    "runtime",
    "analysis",
    "MANIFEST.md",
    "RESULT.txt",
)


def _sha256_file(path: Path, limit: int | None = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        if limit is None:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        else:
            h.update(f.read(limit))
    return h.hexdigest()


def _count_episodes_frames(split_dir: Path) -> dict:
    frames = split_dir / "frames.jsonl"
    if not frames.is_file() or frames.stat().st_size == 0:
        return {"frames_file": False, "n_episodes": 0, "n_frame_rows": 0, "bytes": 0}
    eps = set()
    n = 0
    with frames.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            n += 1
            eps.add(json.loads(line)["episode"])
    return {
        "frames_file": True,
        "n_episodes": len(eps),
        "n_frame_rows": n,
        "bytes": frames.stat().st_size,
        "sha256_1mb": _sha256_file(frames, 1024 * 1024),
    }


def verify(root: Path) -> dict:
    root = root.resolve()
    missing = [name for name in REQUIRED if not (root / name).exists()]
    splits = {}
    for name in (
        "pass1_highway_dev",
        "pass1_highway_test",
        "pass1_ped_dev",
        "pass1_ped_test",
        "fa_test_v2",
    ):
        p = root / name
        splits[name] = _count_episodes_frames(p) if p.exists() else {"missing": True}

    runtime = root / "runtime"
    rt_counts = {}
    zero_files = []
    if runtime.is_dir():
        for split in sorted(x for x in runtime.iterdir() if x.is_dir()):
            eps = [x for x in split.iterdir() if x.is_dir()]
            rt_counts[split.name] = len(eps)
            for ep in eps:
                for f in ep.rglob("*"):
                    if f.is_file() and f.stat().st_size == 0 and f.name != "desktop.ini":
                        zero_files.append(str(f.relative_to(root)))

    total_bytes = 0
    n_files = 0
    for f in root.rglob("*"):
        if f.is_file() and f.name != "desktop.ini":
            n_files += 1
            total_bytes += f.stat().st_size

    ok = (
        not missing
        and splits.get("pass1_highway_test", {}).get("n_episodes", 0) >= 30
        and splits.get("pass1_ped_test", {}).get("n_episodes", 0) >= 14
        and total_bytes > 100 * 1024 * 1024
    )
    return {
        "schema": "crash-pack-verify-v1",
        "root": str(root),
        "utc": datetime.now(timezone.utc).isoformat(),
        "ok": ok,
        "missing_required": missing,
        "splits": splits,
        "runtime_episode_counts": rt_counts,
        "zero_byte_files_sample": zero_files[:50],
        "n_zero_byte_files": len(zero_files),
        "n_files": n_files,
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024 * 1024), 2),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True, help="crash_v2 pack root")
    ap.add_argument("--out", required=True, help="JSON output path")
    args = ap.parse_args(argv)
    result = verify(Path(args.root))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"ok": result["ok"], "total_mb": result["total_mb"], "out": str(out)}, indent=2))
    return 0 if result["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
