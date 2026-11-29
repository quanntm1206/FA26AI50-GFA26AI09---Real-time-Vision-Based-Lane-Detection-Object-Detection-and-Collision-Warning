"""Copy the result data of amendments 74 / 75 / prototype_v2 (small JSON / CSV / logs, no video, no model, no dataset image) into a repo folder
with MANIFEST.json (source path, sha256, size), so report writers can read it from GitHub.

  python scripts/ext75/collect_final_data.py --dst <worktree>/docs/reports/final_RP_data
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

SOURCES = {   # destination subfolder -> glob patterns (Windows paths)
    "a75_scores": ["E:/week_runs/a75/*.json"],
    "a75_phone_bench": ["E:/week_runs/a75/phone_bench/bench_raw/*.json", "E:/week_runs/a75/phone_bench.log"],
    "a75_lyne_phone_runs": ["E:/adastest_data/runs/lyne_phone/*/perf.csv", "E:/adastest_data/runs/lyne_phone/*/meta.txt",
                            "E:/adastest_data/runs/lyne_phone/*/host_power.csv", "E:/adastest_data/runs/lyne_phone/*/DONE"],
    "a75_labels": ["C:/a75_label/labels_export_full.csv", "C:/a75_label/labels_export_half1.csv",
                   "C:/a75_label/labels_export_half2_labeller2.csv", "E:/week_runs/a75/label_map_private*.csv",
                   "E:/week_runs/a75/labels_a75_new.csv", "C:/a75_label_b2/labels.csv", "C:/a75_label_b3/labels.csv"],
    "a75_sbs_clips_index": ["C:/a75_sbs/index.csv", "C:/a75_sbs/README.md"],
    "a74_runtime": ["E:/week_runs/a74/runtime_74.json", "E:/week_runs/a74/*.log"],
    "demo_v2": ["D:/FA26AI71_demo_v2/one120/README.md", "D:/FA26AI71_demo_v2/one120/picks.csv",
                "D:/FA26AI71_demo_v2/one120/demo1_20261004_082052_0000/run/events.csv",
                "D:/FA26AI71_demo_v2/one120/demo1_20261004_082052_0000/run/headless.json",
                "D:/FA26AI71_demo_v2/one120/demo1_20261004_082052_0000/run/metrics.csv"],
}
MAX_MB = 20


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dst", type=Path, required=True)
    a = ap.parse_args()
    man = {"created": datetime.now().isoformat(timespec="seconds"), "files": [], "skipped": []}
    for sub, pats in SOURCES.items():
        for pat in pats:
            for f in sorted(glob.glob(pat)):
                src = Path(f)
                if not src.is_file():
                    continue
                if src.stat().st_size > MAX_MB * 2**20:
                    man["skipped"].append({"src": str(src), "reason": f"> {MAX_MB} MB"})
                    continue
                rel = Path(sub) / (src.parent.name + "__" + src.name if "lyne_phone" in f or "label_a75_b" in f else src.name)
                if "a75_label_b" in f:
                    rel = Path(sub) / f"{src.parent.name}__{src.name}"
                d = a.dst / rel
                d.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, d)
                man["files"].append({"path": str(rel).replace("\\", "/"), "src": str(src), "sha256": sha(d), "bytes": d.stat().st_size})
    man["not_included"] = ["videos (demo recordings D:/FA26AI71_demo_v2/*.mp4, side-by-side clips C:/a75_sbs/*.mp4, label clips C:/a75_label/clips)",
                           "full run folders (E:/adastest_data/runs/*, F:/a75_runs/*: tracks.csv per run)", "models, APKs, datasets"]
    (a.dst / "MANIFEST.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(json.dumps({"files": len(man["files"]), "MB": round(sum(x["bytes"] for x in man["files"]) / 2**20, 1), "skipped": man["skipped"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
