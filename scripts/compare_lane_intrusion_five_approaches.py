"""Read-only, exploratory five-method lane-intrusion comparison on frozen CARLA development records.

This is not a deployment/calibration claim. Temporal method is diagnostic only:
it does not compensate ego motion and must not be used as an APK alert.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from adas_baselines.lane.curve_geometry import CurveGeometryError, crossing_at_five_cm, footprint_clearance_to_boundary

METHODS = ("strict_observed", "linear_continuation", "quadratic_continuation", "quadratic_uncertainty_gate", "causal_median3")
THRESHOLD_M = 0.05


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def episode_key(sample_id: str) -> str:
    if not re.search(r"__f\d+$", sample_id):
        raise ValueError(f"sample has no frame suffix: {sample_id}")
    return re.sub(r"__f\d+$", "", sample_id)


def frame_index(sample_id: str) -> int:
    return int(re.search(r"__f(\d+)$", sample_id).group(1))


def linear_continuation(points: list[list[float]], footprint: list[list[float]], side: str) -> float | None:
    """Fit a line to the first 8 m of observed support; reject long/unstable extrapolation."""
    xy = sorted({(float(p[0]), float(p[1])) for p in points if len(p) >= 2})
    if len(xy) < 6:
        return None
    first = xy[0][0]
    support = [(x, y) for x, y in xy if x <= first + 8.0]
    if len(support) < 6 or support[-1][0] - first < 3.0:
        return None
    x0 = min(float(p[0]) for p in footprint)
    x1 = max(float(p[0]) for p in footprint)
    if first - x0 > 8.0:
        return None
    mx = statistics.mean(x for x, _ in support)
    my = statistics.mean(y for _, y in support)
    den = sum((x - mx) ** 2 for x, _ in support)
    if den <= 1e-9:
        return None
    slope = sum((x - mx) * (y - my) for x, y in support) / den
    intercept = my - slope * mx
    rms = math.sqrt(statistics.mean((slope * x + intercept - y) ** 2 for x, y in support))
    if rms > 0.20 or abs(slope) > 1.0:
        return None
    start, stop = x0 - 0.25, max(x1 + 0.25, first + 0.25)
    count = math.ceil((stop - start) / 0.25)
    boundary = [(start + i * 0.25, slope * (start + i * 0.25) + intercept) for i in range(count + 1)]
    try:
        return -footprint_clearance_to_boundary(boundary, footprint, side=side)
    except CurveGeometryError:
        return None


def summarize(rows: list[dict], method: str) -> dict:
    valid = [(r, r["estimates"][method]) for r in rows if r["estimates"][method] is not None]
    errors = [abs(est - r["ground_truth_intrusion_m"]) for r, est in valid]
    tp = fp = fn = 0
    for r in rows:
        truth = crossing_at_five_cm(r["ground_truth_intrusion_m"])
        est = r["estimates"][method]
        predicted = est is not None and crossing_at_five_cm(est)
        tp += int(truth and predicted)
        fp += int(not truth and predicted)
        fn += int(truth and not predicted)
    return {
        "samples": len(rows), "valid": len(valid), "coverage": len(valid) / len(rows),
        "mae_m_conditional": statistics.mean(errors) if errors else None,
        "p95_abs_m_conditional": sorted(errors)[math.ceil(0.95 * len(errors)) - 1] if errors else None,
        "crossing_tp": tp, "crossing_fp": fp, "crossing_fn": fn,
        "crossing_f1_all_frames": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase-d-run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run, out = args.phase_d_run.resolve(), args.out.resolve()
    if out.exists():
        raise RuntimeError(f"output already exists: {out}")
    manifest = read(run / "manifest.json")
    if manifest.get("split_role") != "development" or not manifest.get("policy_frozen_before_results"):
        raise RuntimeError("requires frozen development records")
    source = Path(manifest["source_run"])
    if digest(source / "manifest.json") != manifest["source_manifest_sha256"]:
        raise RuntimeError("frozen source manifest hash mismatch")
    all_results = {}
    for model in ("clrnet", "laneatt"):
        records = [read(p) for p in sorted((run / "records").glob(f"{model}__*.json"))]
        if len(records) != 378 or len({r["sample_id"] for r in records}) != 378:
            raise RuntimeError(f"{model}: expected 378 unique frozen development records")
        by_episode = defaultdict(list)
        for r in records:
            sid = r["sample_id"]
            pred = read(source / "predictions" / model / f"{sid}.json")
            gt = read(source / "ground_truth" / "records" / f"{sid}.json")
            if pred["image_sha256"] != r["image_sha256"] or gt["image_sha256"] != r["image_sha256"]:
                raise RuntimeError(f"image identity mismatch: {sid}")
            side = r["side"]
            linear = linear_continuation(pred[f"{side}_ground_points_m"], gt["ego_footprint_vehicle_m"], side)
            r["estimates"] = {
                "strict_observed": r["variants"]["D0"]["intrusion_m"],
                "linear_continuation": linear,
                "quadratic_continuation": r["variants"]["D1"]["intrusion_m"],
                "quadratic_uncertainty_gate": r["variants"]["D2"]["intrusion_m"],
                "causal_median3": None,
            }
            by_episode[episode_key(sid)].append(r)
        for sequence in by_episode.values():
            sequence.sort(key=lambda r: frame_index(r["sample_id"]))
            history = []
            last_frame = None
            for r in sequence:
                frame = frame_index(r["sample_id"])
                if last_frame is not None and frame != last_frame + 1:
                    history.clear()
                last_frame = frame
                current = r["estimates"]["quadratic_continuation"]
                if current is None:
                    history.clear()  # no stale carry-forward through detector dropout
                else:
                    history.append(current)
                    history = history[-3:]
                    r["estimates"]["causal_median3"] = statistics.median(history)
        rows = sorted(records, key=lambda r: r["sample_id"])
        all_results[model] = {method: summarize(rows, method) for method in METHODS}
    packet = {
        "schema": "lane-intrusion-five-approaches-exploratory-v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "CARLA development only; no real-world metric accuracy or APK warning permission",
        "source_phase_d_run": str(run), "source_phase_d_manifest_sha256": digest(run / "manifest.json"),
        "source_carla_manifest_sha256": manifest["source_manifest_sha256"],
        "threshold_m": THRESHOLD_M, "models": all_results,
        "method_notes": {
            "strict_observed": "D0: exact observed boundary at current vehicle footprint; fail closed",
            "linear_continuation": "new diagnostic: 8 m local linear support, max 8 m continuation; no uncertainty calibration",
            "quadratic_continuation": "frozen D1: local quadratic support and geometry gates",
            "quadratic_uncertainty_gate": "frozen D2: D1 gated by uncalibrated stress proxy, not confidence interval",
            "causal_median3": "new diagnostic: median of up to 3 consecutive D1 frames, reset on unknown; no ego-motion compensation",
        },
        "warning": "Methods selected/inspected on development data; no unseen confirmation, A73 or road measurements.",
    }
    out.mkdir(parents=True)
    (out / "results.json").write_text(json.dumps(packet, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(out / "results.json"), "models": {m: len(v) for m, v in all_results.items()}}))


if __name__ == "__main__":
    main()
