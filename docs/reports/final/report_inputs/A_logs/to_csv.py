#!/usr/bin/env python3
"""Convert the training logs under A_logs/ (or the original logs they were copied from) to one CSV layout.

Output columns (always this order):
    epoch,train_loss,val_loss,val_f1,val_map50

Units and meaning
  epoch       1-based number of COMPLETED epochs (first epoch = 1). Logs that count from 0 are shifted by +1.
  train_loss  dimensionless. Mean of the logged training loss of that epoch (see the formats below).
  val_loss    dimensionless. Only Ultralytics logs have one (sum of the val/*_loss columns). Empty otherwise.
  val_f1      fraction 0..1. CULane VAL F1 at IoU 0.5 (official evaluator) of the checkpoint saved at that epoch.
              Only filled for the lane student when --student-results is given and a result file exists for the epoch
              (students save every 5 epochs, so only epochs 5, 10, ... have a value). Empty otherwise.
  val_map50   fraction 0..1. Ultralytics metrics/mAP50(B) (BDD val, 7 classes, imgsz 960 val during training). Empty for lane logs.

Supported inputs (auto-detected, or force with --format)
  ultralytics  results.csv of an Ultralytics run. train_loss = sum of every column named train/*_loss,
               val_loss = sum of every column named val/*_loss, exactly as logged (no re-weighting).
  student      stdout of scripts/lane/train_ufldv2_student.py, lines
               "ep E it I/T loss L loc A ex B kd C s/it". E is 0-based. train_loss = mean of the logged "loss" values of that
               epoch (the script prints every 100 iterations, so this is a mean over a sample of iterations).
  clrnet       CLRNet recorder lines "... epoch: E  step: S  lr: ... loss: L ...". E is 0-based. train_loss = mean of the
               logged "loss" values of that epoch (the recorder prints a smoothed value every 100 steps).

Usage
  python to_csv.py D-b/results.csv -o D-b/results_flat.csv
  python to_csv.py stage2_l0.25_seed43.train.log --student-results ufldv2s800_student/results \
      --prefix stage2_l0.25_seed43 -o ufldv2s800_student/train_curve.csv
  python to_csv.py train.log --format clrnet -o clrnet_curve.csv

Standard library only. It reads the files you point it at and writes the CSV; nothing else.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

COLUMNS = ["epoch", "train_loss", "val_loss", "val_f1", "val_map50"]
STUDENT_RE = re.compile(r"^ep (\d+) it (\d+)/(\d+) loss ([0-9.eE+-]+)")
CLRNET_RE = re.compile(r"epoch:\s*(\d+)\s+step:\s*\d+.*?\bloss:\s*([0-9.eE+-]+)")


def detect(path: Path) -> str:
    head = path.read_text(encoding="utf-8", errors="replace").splitlines()[:200]
    if head and "metrics/mAP50(B)" in head[0]:
        return "ultralytics"
    for line in head:
        if STUDENT_RE.match(line):
            return "student"
        if CLRNET_RE.search(line):
            return "clrnet"
    # the student log starts with a warning block, so look further down before giving up
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if STUDENT_RE.match(line):
            return "student"
        if CLRNET_RE.search(line):
            return "clrnet"
    raise SystemExit(f"cannot detect the format of {path}; pass --format")


def from_ultralytics(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for raw in reader:
            r = {k.strip(): v for k, v in raw.items()}
            tr = [float(v) for k, v in r.items() if k.startswith("train/") and k.endswith("_loss") and v not in ("", None)]
            va = [float(v) for k, v in r.items() if k.startswith("val/") and k.endswith("_loss") and v not in ("", None)]
            rows.append({
                "epoch": int(float(r["epoch"])),
                "train_loss": round(sum(tr), 5),
                "val_loss": round(sum(va), 5),
                "val_f1": "",
                "val_map50": r["metrics/mAP50(B)"],
            })
    return rows


def _mean_by_epoch(pairs: list[tuple[int, float]]) -> list[dict]:
    acc: dict[int, list[float]] = defaultdict(list)
    for ep0, loss in pairs:
        acc[ep0 + 1].append(loss)
    return [{"epoch": e, "train_loss": round(sum(v) / len(v), 5), "val_loss": "", "val_f1": "", "val_map50": ""}
            for e, v in sorted(acc.items())]


def from_student(path: Path) -> list[dict]:
    pairs = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = STUDENT_RE.match(line)
        if m:
            pairs.append((int(m.group(1)), float(m.group(4))))
    return _mean_by_epoch(pairs)


def from_clrnet(path: Path) -> list[dict]:
    pairs = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = CLRNET_RE.search(line)
        if m:
            pairs.append((int(m.group(1)), float(m.group(2))))
    return _mean_by_epoch(pairs)


def attach_student_f1(rows: list[dict], results_dir: Path, prefix: str) -> None:
    """results_dir/<prefix>_epNN.json hold {"full": {"f1": ...}}; NN = number of completed epochs."""
    by_epoch = {r["epoch"]: r for r in rows}
    for f in sorted(results_dir.glob(f"{prefix}_ep*.json")):
        m = re.search(r"_ep(\d+)\.json$", f.name)
        if not m:
            continue
        epoch = int(m.group(1))
        f1 = json.loads(f.read_text(encoding="utf-8"))["full"]["f1"]
        by_epoch.setdefault(epoch, {"epoch": epoch, "train_loss": "", "val_loss": "", "val_f1": "", "val_map50": ""})
        by_epoch[epoch]["val_f1"] = f1
    rows[:] = [by_epoch[e] for e in sorted(by_epoch)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", type=Path)
    ap.add_argument("-o", "--out", type=Path, help="output CSV (default: stdout)")
    ap.add_argument("--format", choices=["ultralytics", "student", "clrnet"])
    ap.add_argument("--student-results", type=Path, help="folder with <prefix>_epNN.json (student only)")
    ap.add_argument("--prefix", help="file prefix inside --student-results, e.g. stage2_l0.25_seed43 or w640_seed17")
    a = ap.parse_args()

    fmt = a.format or detect(a.log)
    rows = {"ultralytics": from_ultralytics, "student": from_student, "clrnet": from_clrnet}[fmt](a.log)
    if a.student_results:
        if not a.prefix:
            ap.error("--student-results needs --prefix")
        attach_student_f1(rows, a.student_results, a.prefix)

    out = a.out.open("w", encoding="utf-8", newline="") if a.out else sys.stdout
    try:
        w = csv.DictWriter(out, COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    finally:
        if a.out:
            out.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
