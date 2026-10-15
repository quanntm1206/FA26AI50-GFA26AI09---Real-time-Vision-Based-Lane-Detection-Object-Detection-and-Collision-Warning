"""BASELINE-01: validate a baseline-only YOLOv10n result (Task 2 checklist Baseline 1).

Not wired into role gates in checks.py — run standalone:

  python check_baseline.py --result <result_yolov10n_seed17.json> --baseline-protocol <json>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from common import BDD_CLASSES, FAIL, PASS, det_pack_sha, load_json

DET_PACK_KEY = "bdd100k_det_yolo_v2"


def check_baseline(result: dict, baseline_protocol: dict) -> tuple[str, list[str]]:
    """Return (PASS|FAIL, reasons). reasons empty on PASS."""
    reasons: list[str] = []
    pack_sha = det_pack_sha()
    got_pack = result.get("dataset_pack_sha256")
    if pack_sha == "PENDING_PACK_BUILD":
        reasons.append(f"{DET_PACK_KEY} sha is PENDING_PACK_BUILD in the registry")
    elif got_pack != pack_sha:
        reasons.append(f"dataset_pack_sha256 {got_pack} != registered {DET_PACK_KEY} {pack_sha}")

    for block in ("train", "val"):
        if result.get(block) != baseline_protocol.get(block):
            reasons.append(f"{block} hyperparameters != baseline protocol")

    classes = result.get("classes")
    if classes is None:
        classes = list(result.get("metrics_val", {}).get("per_class_mAP50_95", {}))
    if list(classes) != list(BDD_CLASSES):
        reasons.append(f"classes {list(classes)} != 10 BDD classes in order")

    if result.get("baseline_only") is not True:
        reasons.append("baseline_only is not true")

    mv = result.get("metrics_val") or {}
    if "mAP50_95" not in mv:
        reasons.append("metrics_val missing mAP50_95")
    if "mAP50" not in mv:
        reasons.append("metrics_val missing mAP50")

    return (PASS if not reasons else FAIL), reasons


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--result", type=Path, required=True)
    ap.add_argument("--baseline-protocol", type=Path, required=True)
    a = ap.parse_args(argv)
    status, reasons = check_baseline(load_json(a.result), load_json(a.baseline_protocol))
    tail = (" " + "; ".join(reasons)) if reasons else ""
    print(f"BASELINE-01 {status}{tail}")
    return 0 if status == PASS else 1


if __name__ == "__main__":
    raise SystemExit(main())
