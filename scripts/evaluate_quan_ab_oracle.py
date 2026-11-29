"""Evaluator-only AB upper bounds: visible reference and probability-side oracle."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image

from scripts.evaluate_quan_town05_ego_side import assess_methods
from scripts.lock_quan_z2_validation import local_path
from scripts.validate_quan_carla_roadline_dynamic import sha


def _fit(mask: np.ndarray, *, degree: int, min_rows: int) -> dict | None:
    rows = []
    for y in range(mask.shape[0]):
        xs = np.flatnonzero(mask[y])
        if len(xs):
            rows.append((float(np.median(xs)), float(y)))
    if len(rows) < min_rows or (degree != 0 and rows[-1][1] - rows[0][1] < 90):
        return None
    points = np.asarray(rows, dtype=np.float64)
    if degree == 0:
        ys, xs = points[:, 1], points[:, 0]
    else:
        coefficients = np.polyfit(points[:, 1], points[:, 0], deg=degree)
        residual = np.abs(np.polyval(coefficients, points[:, 1])-points[:, 0])
        keep = residual <= max(20, float(np.quantile(residual, .8)))
        if keep.sum() >= min_rows:
            coefficients = np.polyfit(points[keep, 1], points[keep, 0], deg=degree)
        ys = np.linspace(points[:, 1].min(), points[:, 1].max(), 18)
        xs = np.polyval(coefficients, ys)
    if np.any(xs < 0) or np.any(xs >= mask.shape[1]):
        return None
    return {"pixel_points": [[float(x), float(y)] for x, y in zip(xs, ys)],
            "track_observations": len(rows),
            "observed_y_range": [float(points[:, 1].min()), float(points[:, 1].max())],
            "oracle_evaluator_only": True}


def evaluate(protocol_path: Path, output_dir: Path) -> dict:
    if output_dir.exists():
        raise RuntimeError("AB oracle output exists")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if (protocol.get("schema") not in ("quan-ab0-offline-oracle-protocol-v1",
                                        "quan-ab0b-row-trace-amendment-v1")
            or protocol.get("status") not in ("LOCKED_BEFORE_ORACLE_SCORING",
                                              "AMENDED_AFTER_POLYNOMIAL_DIAGNOSTIC")
            or protocol.get("oracle_evaluator_only") is not True
            or protocol.get("predictor_oracle_access_allowed") is not False):
        raise RuntimeError("AB oracle protocol mismatch")
    for item in protocol["sources"].values():
        if sha(Path(item["path"])) != item["sha256"]:
            raise RuntimeError("AB frozen source drift")
    refs = json.loads(Path(protocol["sources"]["references"]["path"]).read_text(
        encoding="utf-8"))
    probs = json.loads(Path(protocol["sources"]["probabilities"]["path"]).read_text(
        encoding="utf-8"))
    lock = json.loads(Path(protocol["sources"]["y_lock"]["path"]).read_text(
        encoding="utf-8"))
    q0_item = lock["files"]["q0"]
    if sha(Path(q0_item["path"])) != q0_item["sha256"]:
        raise RuntimeError("AB Q0 source drift")
    q0 = json.loads(Path(q0_item["path"]).read_text(encoding="utf-8"))
    thresholds = {key: q0["metric"][key] for key in (
        "row_distance_px_max", "min_visible_overlap_rows", "min_paint_row_recall",
        "min_conditional_alignment")}
    references = {(r["route"], r["sample_id"]): r for r in refs["records"]}
    if len(references) != 60:
        raise RuntimeError("AB duplicate reference identity")
    started = time.monotonic()
    rows = []
    for item in probs["rows"]:
        if time.monotonic()-started > protocol["budget"]["max_offline_seconds"]:
            raise RuntimeError("AB offline time cap")
        key = (item["route"], item["sample_id"])
        ref = references[key]
        if (item["rgb_sha256"] != ref["rgb_sha256"]
                or item["timestamp_ns"] != ref["timestamp_ns"]
                or item["frame_index"] != ref["frame_index"]):
            raise RuntimeError("AB probability-reference registration mismatch")
        probability_path = local_path(item["probability_path"])
        if sha(probability_path) != item["probability_sha256"]:
            raise RuntimeError("AB probability drift")
        probability = np.load(probability_path, allow_pickle=False).astype(np.float32)
        if probability.shape != (288, 800):
            raise RuntimeError("AB probability shape mismatch")
        predicted = cv2.resize(probability, (1640, 590)) >= protocol["threshold"]
        side_masks = {}
        for side in ("left", "right"):
            source = ref["side_masks"][side]
            path = Path(source["path"])
            if sha(path) != source["sha256"]:
                raise RuntimeError("AB reference mask drift")
            side_masks[side] = np.asarray(Image.open(path).convert("L")) == 255
        for method in protocol["methods"]:
            for degree in protocol["fit_degrees"]:
                candidates = []
                support = {}
                for side in ("left", "right"):
                    reference_mask = side_masks[side]
                    if method in ("reference_visible_support_sanity",
                                  "reference_row_trace"):
                        observed = reference_mask
                    else:
                        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))
                        near = cv2.dilate(reference_mask.astype(np.uint8), kernel) > 0
                        observed = predicted & near
                    support[side] = {"reference_pixels": int(reference_mask.sum()),
                                     "observed_pixels": int(observed.sum()),
                                     "observed_rows": int(np.any(observed, axis=1).sum())}
                    candidate = _fit(observed, degree=degree,
                                     min_rows=protocol["min_support_rows"])
                    if candidate is not None:
                        candidates.append(candidate)
                assessed = assess_methods(candidates,
                                          {"oracle": list(range(len(candidates)))},
                                          side_masks["left"], side_masks["right"],
                                          thresholds=thresholds)["oracle"]
                rows.append({"route": item["route"], "sample_id": item["sample_id"],
                             "frame_index": item["frame_index"],
                             "method": method, "fit_degree": degree,
                             "probability_sha256": item["probability_sha256"],
                             "support": support, "candidate_count": len(candidates),
                             "matched_sides": assessed["matched_sides"],
                             "unknown_candidate_count": assessed["unknown_candidate_count"],
                             "shifted_match_count": assessed["shifted_match_count"],
                             "assessments": assessed["assessments"]})
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["method"], row["fit_degree"], row["route"])].append(row)
    summaries = []
    for (method, degree, route), group in sorted(grouped.items()):
        if len(group) != 30:
            raise RuntimeError("AB route/method coverage mismatch")
        summaries.append({"method": method, "fit_degree": degree, "route": route,
                          "frames": len(group),
                          "two_side_frames": sum(len(r["matched_sides"]) == 2 for r in group),
                          "left_match_frames": sum("left" in r["matched_sides"] for r in group),
                          "right_match_frames": sum("right" in r["matched_sides"] for r in group),
                          "shifted_match_total": sum(r["shifted_match_count"] for r in group),
                          "median_left_observed_rows": float(np.median(
                              [r["support"]["left"]["observed_rows"] for r in group])),
                          "median_right_observed_rows": float(np.median(
                              [r["support"]["right"]["observed_rows"] for r in group]))})
    output_dir.mkdir(parents=True)
    raw = output_dir / "oracle_records.jsonl"
    with raw.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    result = {"schema": "quan-ab1-offline-upper-bound-v1",
              "status": "EVALUATOR_ONLY_DIAGNOSTIC",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "protocol_sha256": sha(protocol_path),
              "script_sha256": sha(Path(__file__)),
              "raw_records_path": str(raw), "raw_records_sha256": sha(raw),
              "record_count": len(rows), "summaries": summaries,
              "elapsed_seconds": time.monotonic()-started,
              "oracle_evaluator_only": True,
              "predictor_oracle_access_allowed": False,
              "claim_scope": "CARLA upper bound diagnostic; oracle not deployable",
              "warning_enabled": False}
    (output_dir / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.protocol, args.output_dir)
    print(json.dumps({"status": result["status"], "summaries": result["summaries"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
