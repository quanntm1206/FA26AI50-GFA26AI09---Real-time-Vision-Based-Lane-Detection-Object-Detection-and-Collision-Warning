"""Vendor the frozen Lane RV2 research modules (marking v5/v6, C10-C14, BDD sampler, crossing scorers, CARLA capture/label/GT
tools) from the artifact tree into ``src/adas_baselines/lane/rv2``.

The transform is mechanical and limited to two things, so the code that produced the frozen decision packets is kept
line-for-line:
  1. ``sys.path.insert(...)`` + plain imports of sibling research modules -> relative package imports;
  2. the module anchor ``HERE = Path(__file__).resolve().parent`` -> ``HERE = art("<original artifact dir>")`` so every
     relative read/write (protocols, selections, samples, outputs) still resolves to the original artifact location
     (root configurable with the ``QUAN_LANE_ARTIFACTS`` environment variable).
The hard-coded main-repo constant ``REPO`` becomes this checkout (sys.path lines using REPO are kept).
A provenance header with the source path and SHA-256 is added to each file; ``rv2/MANIFEST.json`` lists them.

Usage: python scripts/lane/vendor_rv2.py [--artifacts E:/FA26AI71_Quan/artifacts/lane/intrusion_next] [--check]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEST = REPO / "src" / "adas_baselines" / "lane" / "rv2"
SOURCES = [
    "cq_lane6_screen_20261002/screen_score_v1.py",
    "cs_finetune_arms_20261002/arms_score.py",
    "cx_round2_20261002/arms_score_r2.py",
    "ch_near_wheel_pipeline_20261002/predictor_ch.py",
    "ch_near_wheel_pipeline_20261002/capture_ch_r6.py",
    "ch_near_wheel_pipeline_20261002/label_ch_v6.py",
    "ch_near_wheel_pipeline_20261002/oracle_audit_ch.py",
    "di_round4_20261002/boundary_geometry_v2.py",
    "di_round4_20261002/marking_a_r4.py",
    "di_round4_20261002/arms_score_r4.py",
    "dl_marking_v5_20261003/marking_v5.py",
    "dl_marking_v5_20261003/marking_cnn_v5.py",
    "dl_marking_v5_20261003/gt_marking_v5.py",
    "do_marking_v6_20261003/c10.py",
    "do_marking_v6_20261003/c11.py",
    "do_marking_v6_20261003/c12.py",
    "do_marking_v6_20261003/c13.py",
    "dv_bdd_marking_20261003/bdd_stream.py",
    "dv_bdd_marking_20261003/bdd_marking.py",
    "dv_bdd_marking_20261003/c14.py",
]
LOCAL = {Path(s).stem for s in SOURCES}
HERE_RE = re.compile(r"^HERE = Path\(__file__\)\.resolve\(\)\.parent\s*$")
SYSPATH_RE = re.compile(r"^\s*sys\.path\.insert\(0, str\(.*\)\)\s*(#.*)?$")
IMPORT_AS_RE = re.compile(r"^(\s*)import (\w+) as (\w+)(.*)$")
IMPORT_RE = re.compile(r"^(\s*)import (\w+)(\s*(#.*)?)$")
FROM_RE = re.compile(r"^(\s*)from (\w+) import (.*)$")
REPO_RE = re.compile(r"^REPO = Path\(r\"E:.*\"\)\s*$")


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def transform(text: str, origin_dir: str) -> tuple[str, dict]:
    out, stats = [], {"here": 0, "syspath": 0, "imports": 0}
    for line in text.splitlines():
        if HERE_RE.match(line):
            out.append("from .paths import art  # noqa: E402  (rv2 vendoring)")
            out.append(f'HERE = art("{origin_dir}")  # rv2 vendoring: original artifact location')
            stats["here"] += 1
            continue
        if REPO_RE.match(line):
            out.append("REPO = Path(__file__).resolve().parents[4]  # rv2 vendoring: this checkout (was a hard-coded main-repo path)")
            stats["repo"] = stats.get("repo", 0) + 1
            continue
        if SYSPATH_RE.match(line) and "REPO" not in line:
            out.append(re.sub(r"\S.*", "# rv2 vendoring: sys.path hack removed (package-relative imports)", line, count=1))
            stats["syspath"] += 1
            continue
        m = IMPORT_AS_RE.match(line)
        if m and m.group(2) in LOCAL:
            out.append(f"{m.group(1)}from . import {m.group(2)} as {m.group(3)}{m.group(4)}")
            stats["imports"] += 1
            continue
        m = IMPORT_RE.match(line)
        if m and m.group(2) in LOCAL:
            out.append(f"{m.group(1)}from . import {m.group(2)}{m.group(3)}")
            stats["imports"] += 1
            continue
        m = FROM_RE.match(line)
        if m and m.group(2) in LOCAL:
            out.append(f"{m.group(1)}from .{m.group(2)} import {m.group(3)}")
            stats["imports"] += 1
            continue
        out.append(line)
    return "\n".join(out) + "\n", stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--artifacts", default="E:/FA26AI71_Quan/artifacts/lane/intrusion_next")
    ap.add_argument("--check", action="store_true", help="only verify that MANIFEST source hashes still match")
    a = ap.parse_args()
    root = Path(a.artifacts)
    manifest_path = DEST / "MANIFEST.json"
    if a.check:
        man = json.loads(manifest_path.read_text(encoding="utf-8"))
        bad = [m["source"] for m in man["modules"] if sha256(root / m["source"]) != m["source_sha256"]]
        print("source hashes", "OK" if not bad else f"CHANGED: {bad}")
        return 1 if bad else 0
    DEST.mkdir(parents=True, exist_ok=True)
    modules = []
    for rel in SOURCES:
        src = root / rel
        origin_dir = Path(rel).parent.as_posix()
        body, stats = transform(src.read_text(encoding="utf-8"), origin_dir)
        header = (f"# Vendored by scripts/lane/vendor_rv2.py from {rel} (sha256 {sha256(src)}).\n"
                  "# Only imports and the HERE anchor were rewritten; logic is unchanged. Do not edit by hand - re-vendor.\n")
        if body.startswith('"""'):
            end = body.index('"""', 3) + 3
            body = body[:end] + "\n" + header + body[end:]
        else:
            body = header + body
        dst = DEST / src.name
        dst.write_text(body, encoding="utf-8", newline="\n")
        modules.append({"module": src.stem, "source": rel, "source_sha256": sha256(src), "vendored_sha256": sha256(dst), **stats})
        print(f"{rel:58s} here={stats['here']} syspath={stats['syspath']} imports={stats['imports']}")
    manifest_path.write_text(json.dumps({"schema": "quan-lane-rv2-vendor-manifest-v1", "artifacts_default": a.artifacts,
                                         "env_override": "QUAN_LANE_ARTIFACTS", "modules": modules}, indent=1) + "\n",
                             encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
