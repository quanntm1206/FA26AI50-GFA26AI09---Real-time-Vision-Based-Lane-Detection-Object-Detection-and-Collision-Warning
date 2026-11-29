"""Official CULane evaluator (external/lane/ufld/evaluation/culane/evaluate, IoU 0.5, width 30) on list subsets.

Run in WSL. Scores one prediction dir (CULane-layout .lines.txt files) against several list files:
  python scripts/lane/eval_subset.py --pred <run>/validation/<ckpt>/predictions \
      --lists full=/mnt/e/.../CULane/list/val.txt curve=/mnt/d/FA26AI71_lane_curve/c0/val_curve.txt \
      --out result.json
Lists are image paths like /driver_23_30frame/xxx.MP4/00020.jpg (one per line).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

REPO_MAIN = Path(os.environ.get("ADAS_PROJECT_ROOT", "/mnt/e/Đồ án/FA26AI71_Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance"))
EVAL = REPO_MAIN / "external/lane/ufld/evaluation/culane/evaluate"
CULANE = Path(os.environ.get("CULANE_ROOT", "/mnt/e/Đồ án/data/canonical/CULane"))


def run_eval(pred: Path, list_file: Path) -> dict:
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "out.txt"
        subprocess.run([str(EVAL), "-a", f"{CULANE}/", "-d", f"{pred}/", "-i", f"{CULANE}/", "-l", str(list_file),
                        "-w", "30", "-t", "0.5", "-c", "1640", "-r", "590", "-f", "1", "-o", str(out)],
                       check=True, capture_output=True)
        txt = out.read_text()
    g = lambda k: float(re.search(rf"{k}:\s*([0-9.]+)", txt).group(1))
    return {"tp": int(g("tp")), "fp": int(g("fp")), "fn": int(g("fn")), "precision": g("precision"),
            "recall": g("recall"), "f1": g("Fmeasure")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--lists", nargs="+", required=True, help="name=path")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    res = {"pred": str(a.pred)}
    for item in a.lists:
        name, path = item.split("=", 1)
        res[name] = {"list": path, "images": sum(1 for l in Path(path).read_text().splitlines() if l.strip()),
                     **run_eval(a.pred, Path(path))}
    if a.out:
        a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
