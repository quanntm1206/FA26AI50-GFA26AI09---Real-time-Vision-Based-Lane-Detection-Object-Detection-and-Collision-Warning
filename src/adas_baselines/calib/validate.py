"""Independent cross-cue validation gates for self-calibrated profiles.

Gates are pre-registered in configs/calib/self_calib_validation_v1.json.

V1 -- size-prior vs ground-contact range agreement.
V2 -- lane parallelism on holdout frames.
V3 -- ego-lane width sanity vs design prior.

calibration_valid may become true only when V1 AND V2 AND V3 pass on HOLDOUT.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from adas_baselines.calib.self_calib import (
    FAR_X_M,
    NEAR_X_M,
    WIDTH_BAND_HI_M,
    WIDTH_BAND_LO_M,
    _ego_widths_in_band,
    _project_side,
    _side_points,
    _width_at,
    detection_ground_contact,
    profile_from_dict,
)
from adas_baselines.lane.intrusion import CameraProfile

VALIDATED_METHOD = (
    "self-calibrated (lane geometry + IMU) and cross-cue validated "
    "(size-prior vs ground-contact), not surveyed"
)

DEFAULT_GATES_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "calib" / "self_calib_validation_v1.json"
)

VEHICLE_CLASSES = {"car", "truck", "bus"}


def load_validation_gates(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path else DEFAULT_GATES_PATH
    doc = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ValueError("validation gates must be a JSON object")
    return doc


def _box_height_px(det: dict[str, Any]) -> float | None:
    bbox = det.get("bbox_xyxy_px")
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    return float(bbox[3]) - float(bbox[1])


def _collect_ln_ratios(
    track_rows: Sequence[dict[str, Any]],
    risk_rows: Sequence[dict[str, Any]],
    profile: CameraProfile,
    gates: dict[str, Any],
) -> list[float]:
    v1 = gates["v1_range_agreement"]
    min_h = float(v1.get("min_box_height_px", 40))
    r_lo = float(v1.get("range_min_m", 8))
    r_hi = float(v1.get("range_max_m", 60))
    classes = set(v1.get("broad_classes", list(VEHICLE_CLASSES)))

    det_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for row in track_rows:
        fid = str(row.get("frame_id", ""))
        for det in row.get("detections") or []:
            tid = str(det.get("track_id", ""))
            det_by_key[(fid, tid)] = det

    ratios: list[float] = []
    for row in risk_rows:
        bc = str(row.get("broad_class") or "")
        if bc not in classes:
            continue
        cues = row.get("cues") or {}
        size = cues.get("size") or {}
        r_size = size.get("value_m")
        if r_size is None:
            continue
        try:
            r_size_f = float(r_size)
        except (TypeError, ValueError):
            continue
        if not (r_lo <= r_size_f <= r_hi):
            continue
        fid = str(row.get("frame_id", ""))
        tid = str(row.get("track_id", ""))
        det = det_by_key.get((fid, tid))
        if det is None:
            det = {
                "contact_point_px": row.get("contact_point_px"),
                "bbox_xyxy_px": row.get("bbox_xyxy_px"),
                "truncated": row.get("truncated", False),
                "broad_class": bc,
            }
        if det.get("truncated"):
            continue
        bh = _box_height_px(det)
        if bh is None or bh < min_h:
            continue
        gc = detection_ground_contact(det, profile)
        if gc is None:
            continue
        r_ground = float(gc[0])
        if r_ground <= 0.1 or r_size_f <= 0.1:
            continue
        if not (r_lo <= r_ground <= r_hi):
            continue
        ratios.append(abs(math.log(r_ground / r_size_f)))
    return ratios


def evaluate_v1(
    track_rows: Sequence[dict[str, Any]],
    risk_rows: Sequence[dict[str, Any]],
    profile: dict[str, Any] | CameraProfile,
    gates: dict[str, Any],
) -> dict[str, Any]:
    prof = profile if isinstance(profile, CameraProfile) else profile_from_dict(profile)
    v1 = gates["v1_range_agreement"]
    ratios = _collect_ln_ratios(track_rows, risk_rows, prof, gates)
    n = len(ratios)
    med = float(np.median(ratios)) if ratios else float("inf")
    p90 = float(np.percentile(ratios, 90)) if ratios else float("inf")
    passed = (
        n >= int(v1.get("min_n", 300))
        and med <= float(v1.get("median_abs_ln_max", 0.10))
        and p90 <= float(v1.get("p90_abs_ln_max", 0.30))
    )
    return {
        "gate": "V1",
        "n": n,
        "median_abs_ln": med if ratios else None,
        "p90_abs_ln": p90 if ratios else None,
        "pass": bool(passed),
        "ln_ratios": ratios,
    }


def evaluate_v2(
    lane_rows: Sequence[dict[str, Any]],
    profile: dict[str, Any] | CameraProfile,
    gates: dict[str, Any],
    *,
    min_conf: float = 0.5,
) -> dict[str, Any]:
    prof = profile if isinstance(profile, CameraProfile) else profile_from_dict(profile)
    v2 = gates["v2_lane_parallelism"]
    errs: list[float] = []
    for row in lane_rows:
        if row.get("status") not in (None, "ok"):
            continue
        left_px = _side_points(row, "ego_left", min_conf)
        right_px = _side_points(row, "ego_right", min_conf)
        if left_px is None or right_px is None:
            continue
        left = _project_side(left_px, prof)
        right = _project_side(right_px, prof)
        w10 = _width_at(left, right, NEAR_X_M)
        w25 = _width_at(left, right, FAR_X_M)
        if w10 is None or w25 is None or w10 <= 0.05:
            continue
        errs.append(abs(w25 / w10 - 1.0))
    med = float(np.median(errs)) if errs else float("inf")
    passed = bool(errs) and med <= float(v2.get("median_abs_ratio_err_max", 0.08))
    return {
        "gate": "V2",
        "n": len(errs),
        "median_abs_width_ratio_err": med if errs else None,
        "pass": passed,
    }


def evaluate_v3(
    lane_rows: Sequence[dict[str, Any]],
    profile: dict[str, Any] | CameraProfile,
    gates: dict[str, Any],
    *,
    min_conf: float = 0.5,
) -> dict[str, Any]:
    prof = profile if isinstance(profile, CameraProfile) else profile_from_dict(profile)
    v3 = gates["v3_lane_width"]
    prior = float(v3.get("prior_m", 3.75))
    tol = float(v3.get("tolerance_m", 0.30))
    widths = _ego_widths_in_band(
        lane_rows,
        prof,
        min_conf=min_conf,
        x_lo=float(v3.get("x_lo_m", WIDTH_BAND_LO_M)),
        x_hi=float(v3.get("x_hi_m", WIDTH_BAND_HI_M)),
    )
    med = float(np.median(widths)) if widths else float("nan")
    passed = bool(widths) and abs(med - prior) <= tol
    return {
        "gate": "V3",
        "n": len(widths),
        "median_width_m": med if widths else None,
        "prior_m": prior,
        "tolerance_m": tol,
        "pass": passed,
    }


def validate_calibration(
    *,
    profile: dict[str, Any],
    lane_rows: Sequence[dict[str, Any]],
    track_rows: Sequence[dict[str, Any]] | None = None,
    risk_rows: Sequence[dict[str, Any]] | None = None,
    gates: dict[str, Any] | None = None,
    gates_path: str | Path | None = None,
    split: str = "holdout",
) -> dict[str, Any]:
    """Run V1-V3. Set calibration_valid true only on holdout when all pass."""
    g = gates if gates is not None else load_validation_gates(gates_path)
    v1 = evaluate_v1(track_rows or [], risk_rows or [], profile, g)
    v2 = evaluate_v2(lane_rows, profile, g)
    v3 = evaluate_v3(lane_rows, profile, g)
    all_pass = bool(v1["pass"] and v2["pass"] and v3["pass"])
    allow_valid = str(split).lower() == "holdout" and all_pass
    out_profile = dict(profile)
    if allow_valid:
        out_profile["calibration_valid"] = True
        out_profile["calibration_method"] = VALIDATED_METHOD
    else:
        out_profile["calibration_valid"] = False
    return {
        "schema": "self-calib-validation-v1",
        "split": split,
        "v1": {k: v for k, v in v1.items() if k != "ln_ratios"},
        "v2": v2,
        "v3": v3,
        "all_pass": all_pass,
        "calibration_valid": bool(allow_valid),
        "profile": out_profile,
        "v1_ln_ratios": v1.get("ln_ratios") or [],
    }
