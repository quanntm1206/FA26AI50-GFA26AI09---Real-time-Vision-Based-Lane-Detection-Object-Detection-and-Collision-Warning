"""Offline merged-vs-split truck prior evaluation (study E1).

Cues
  phone: height-only range, same formula as the phone app RangeSizePrior
         (range = max(fy * H / h_px - bumper, 0)).
  pc_fusion: estimate_size_range + estimate_ground_contact_range + fuse_range_cues.
         Size range is shifted by the same bumper offset so both cues match a
         bumper-gap ground truth. Yaw defaults to 0 (rear view, W_eff = W).

Priors
  P0: one prior for every frame (priors['P0']).
  P1: track-majority of decide() labels. articulated_truck -> container_rig,
      single_unit_truck -> box_truck, anything else -> P0.
  P1-oracle: track['group'].
  P1-noisy: per-frame decide(), no smoothing.
  The frozen vehicle_type_inference map sends both truck head classes to
  heavy_truck, which cannot select a split prior. E1 calls decide() with a
  copy of those thresholds whose truck output_label_map is the identity.
  The protocol file is not modified. P1-production keeps the frozen map and
  uses priors['heavy_truck'] when that label is returned, else P0.

TTC: estimate_ttc(..., method='linear_regression') on a trailing window, and
FcwScale on ln(box height). Warnings are TTC <= 1.5 s and <= 3.0 s (no debounce).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[4]
_PKG = Path(__file__).resolve().parents[2]
for _path in (_REPO / "src", _PKG / "runtime", _PKG / "machine"):
    _text = str(_path)
    if _text not in sys.path:
        sys.path.insert(0, _text)

from adas_baselines.depth.geometric import (  # noqa: E402
    estimate_ground_contact_range,
    estimate_size_range,
    fuse_range_cues,
)
from adas_baselines.depth.ttc import DistanceObservation, estimate_ttc  # noqa: E402
from adas_baselines.lane.intrusion import CameraProfile  # noqa: E402
from fcw_scale import FcwScale  # noqa: E402
from vehicle_type_infer import decide, load_thresholds  # noqa: E402

PRIOR_MODES = ("P0", "P1", "P1-oracle", "P1-noisy", "P1-production")
BINS = (("0-20", 0.0, 20.0), ("20-40", 20.0, 40.0), ("40-80", 40.0, 80.0))
WARN_S = (1.5, 3.0)
HEAD_TO_GROUP = {
    "single_unit_truck": "box_truck",
    "articulated_truck": "container_rig",
}

# Phone app asset, read 2026-10-22. Live default is the class prior (vehicleTypeOn defaults false).
PHONE_CLASS_TRUCK = {
    "length_m": 9.7395,
    "width_m": 2.5903,
    "height_m": 3.2128,
    "sigma_m": 0.4144,
    "source": r"E:\wt_cursor_android\apps\android\app\src\proto\assets\size_prior_v1.json",
    "lines": "19-24",
    "key": "classes.truck",
}
PHONE_HEAVY_TRUCK = {
    "length_m": 9.1366,
    "width_m": 2.6047,
    "height_m": 3.3732,
    "sigma_m": 0.3886,
    "source": r"E:\wt_cursor_android\apps\android\app\src\proto\assets\size_prior_v1.json",
    "lines": "92-97",
    "key": "vehicle_types.heavy_truck",
}
PHONE_BUMPER_DEFAULT_M = 1.6  # ProtoActivity.kt:116
PHONE_BBOX_SIGMA_PX = 2.0  # RangeSizePrior.EDGE_PX


def experiment_thresholds(base: dict | None = None) -> dict:
    """Copy of the frozen thresholds with an identity truck map so decide() can split."""
    thr = copy.deepcopy(base if base is not None else load_thresholds())
    truck_map = dict(thr.get("output_label_map", {}).get("truck", {}))
    truck_map["single_unit_truck"] = "single_unit_truck"
    truck_map["articulated_truck"] = "articulated_truck"
    thr.setdefault("output_label_map", {})["truck"] = truck_map
    return thr


def phone_size_range(height_m: float, sigma_m: float, box_h_px: float, fy: float, bumper_m: float) -> tuple[float, float] | None:
    """Port of RangeSizePrior.rangeFromHeight. None when the bumper gap is not positive."""
    if box_h_px <= 1.0 or height_m <= 0 or fy <= 0:
        return None
    range_cam = fy * height_m / box_h_px
    gap = range_cam - bumper_m
    if gap <= 0:
        return None
    sigma = range_cam * math.sqrt((sigma_m / height_m) ** 2 + (PHONE_BBOX_SIGMA_PX / box_h_px) ** 2)
    return gap, max(sigma, 1e-6)


def _top1(probs: dict | None) -> tuple[str | None, float]:
    if not probs:
        return None, 0.0
    name = max(probs, key=lambda key: float(probs[key]))
    return str(name), float(probs[name])


def frame_label(frame: dict, box: list[float], thr: dict, prob_key: str) -> str | None:
    top1, conf = _top1(frame.get(prob_key))
    if top1 is None:
        return None
    try:
        decided = decide("truck", float(box[3] - box[1]), top1, conf, thr, "e1")
    except ValueError:
        return None
    if decided is None:
        return None
    return str(decided["label"])


def assigned_groups(track: dict, mode: str, thr: dict, *, box_key: str = "box_xyxy", prob_key: str = "subtype_probs") -> list[str | None]:
    """Group name used to pick a split prior on each frame, or None meaning P0."""
    labels = []
    boxes = []
    for frame in track["frames"]:
        box = frame.get(box_key)
        boxes.append(box)
        if box is None:
            labels.append(None)
        else:
            labels.append(frame_label(frame, box, thr, prob_key))
    if mode in ("P0",):
        return [None] * len(labels)
    if mode == "P1-oracle":
        group = track.get("group")
        return [group if group in HEAD_TO_GROUP.values() else None] * len(labels)
    if mode == "P1-production":
        # Frozen decide() map collapses both truck bodies to heavy_truck.
        return ["heavy_truck" if label == "heavy_truck" else None for label in labels]
    mapped = [HEAD_TO_GROUP.get(label) for label in labels]
    if mode == "P1-noisy":
        return mapped
    if mode == "P1":
        votes = [group for group in mapped if group is not None]
        box_n = votes.count("box_truck")
        rig_n = votes.count("container_rig")
        if box_n > rig_n:
            chosen = "box_truck"
        elif rig_n > box_n:
            chosen = "container_rig"
        else:
            chosen = None
        return [chosen] * len(labels)
    raise ValueError(f"unknown prior mode {mode}")


def _dims_for(group: str | None, priors: dict) -> dict:
    if group is None:
        return priors["P0"]
    if group in priors:
        return priors[group]
    return priors["P0"]


def _camera_profile(camera: dict) -> CameraProfile:
    width = int(camera["image_width"])
    height = int(camera["image_height"])
    return CameraProfile(
        camera_id="e1",
        image_width=width,
        image_height=height,
        fx=float(camera["fx"]),
        fy=float(camera["fy"]),
        cx=float(camera["cx"]),
        cy=float(camera["cy"]),
        distortion_coefficients=tuple(camera.get("distortion") or (0.0, 0.0, 0.0, 0.0, 0.0)),
        camera_height_m=float(camera["camera_height_m"]),
        camera_pitch_deg=float(camera.get("camera_pitch_deg", 0.0)),
        camera_yaw_deg=float(camera.get("camera_yaw_deg", 0.0)),
        camera_roll_deg=float(camera.get("camera_roll_deg", 0.0)),
        camera_offset_from_vehicle_center_m=float(camera.get("camera_offset_m", 0.0)),
        calibration_method="e1",
        calibration_error=0.0,
    )


def _range_bin(distance_m: float) -> str | None:
    for name, low, high in BINS:
        if low < distance_m <= high or (low == 0.0 and 0.0 <= distance_m <= high):
            return name
    return None


def predict_ranges(track: dict, camera: dict, priors: dict, mode: str, thr: dict, *, cue: str, box_key: str, prob_key: str) -> list[dict]:
    profile = _camera_profile(camera) if cue == "pc_fusion" else None
    bumper = float(camera.get("bumper_offset_m", 0.0))
    pixel_sigma = float(camera.get("bbox_sigma_px", PHONE_BBOX_SIGMA_PX))
    groups = assigned_groups(track, mode, thr, box_key=box_key, prob_key=prob_key)
    rows = []
    for frame, group in zip(track["frames"], groups, strict=True):
        box = frame.get(box_key)
        dims = _dims_for(group, priors)
        row = {
            "t": float(frame["t"]),
            "gt_range_m": float(frame["gt_range_m"]),
            "group": track.get("group"),
            "prior_group": group,
            "prior_height_m": float(dims["height_m"]),
            "box": box,
            "size_m": None,
            "fused_m": None,
            "phone_m": None,
            "abstain": True,
        }
        if box is None:
            rows.append(row)
            continue
        x1, y1, x2, y2 = (float(v) for v in box)
        box_h = y2 - y1
        box_w = x2 - x1
        phone = phone_size_range(float(dims["height_m"]), float(dims["sigma_m"]), box_h, float(camera["fy"]), bumper)
        if phone is not None:
            row["phone_m"] = phone[0]
        if cue == "phone":
            row["abstain"] = phone is None
            rows.append(row)
            continue
        ts = int(round(row["t"] * 1e9))
        size = estimate_size_range(
            fx=float(camera["fx"]),
            fy=float(camera["fy"]),
            bbox_width_px=box_w,
            bbox_height_px=box_h,
            object_width_m=float(dims["width_m"]),
            object_height_m=float(dims["height_m"]),
            object_length_m=float(dims["length_m"]),
            yaw_deg=float(frame.get("yaw_deg", 0.0)),
            dimension_sigma_m=float(dims["sigma_m"]),
            bbox_sigma_px=pixel_sigma,
            timestamp_ns=ts,
        )
        size_m = None
        if size.valid and size.longitudinal_m is not None:
            shifted = float(size.longitudinal_m) - bumper
            if shifted > 0:
                size_m = shifted
                size = type(size)(
                    size.source,
                    shifted,
                    size.sigma_m,
                    lateral_m=size.lateral_m,
                    timestamp_ns=ts,
                    reason_codes=size.reason_codes,
                )
            else:
                size = type(size).invalid("size", "SIZE_BEHIND_BUMPER", timestamp_ns=ts)
        row["size_m"] = size_m
        assert profile is not None
        ground = estimate_ground_contact_range(
            contact_point_px=((x1 + x2) / 2.0, y2),
            camera_profile=profile,
            contact_point_sigma_px=pixel_sigma,
            front_bumper_x_m=bumper,
            timestamp_ns=ts,
        )
        fused = fuse_range_cues(track_id=str(track["track_id"]), cues=(size, ground), timestamp_ns=ts)
        row["fused_m"] = fused.range_longitudinal_m
        row["abstain"] = fused.range_longitudinal_m is None
        row["reason_codes"] = list(fused.reason_codes)
        rows.append(row)
    return rows


def _absrel(pred: float | None, gt: float) -> float | None:
    if pred is None or gt <= 0 or not math.isfinite(pred):
        return None
    return abs(pred - gt) / gt


def _ttc_series(times: list[float], distances: list[float | None], window: int) -> list[float | None]:
    out: list[float | None] = []
    hist: list[DistanceObservation] = []
    for time_s, distance in zip(times, distances, strict=True):
        if distance is None or distance <= 0:
            out.append(None)
            continue
        if hist and time_s <= hist[-1].timestamp_seconds:
            out.append(None)
            continue
        hist.append(DistanceObservation(time_s, float(distance)))
        if len(hist) < 2:
            out.append(None)
            continue
        window_obs = hist[-window:]
        try:
            estimate = estimate_ttc(window_obs, method="linear_regression")
        except ValueError:
            out.append(None)
            continue
        out.append(estimate.ttc_seconds)
    return out


def _scale_ttc(track_id: str, rows: list[dict]) -> list[float | None]:
    scale = FcwScale(threshold_s=3.0, debounce=1, lead_source="lane")
    values = []
    for row in rows:
        box = row["box"]
        ts = int(round(row["t"] * 1e9))
        track_row = None
        if box is not None:
            track_row = {"detections": [{"track_id": track_id, "bbox_xyxy_px": list(box)}]}
        risk = [{
            "track_id": track_id,
            "lane_relation": {"relation": "SAME_LANE"},
            "risk": {"in_ego_path": True},
            "fused": {"range_longitudinal_m": row["gt_range_m"] if row["gt_range_m"] > 0 else 1.0},
        }]
        update = scale.update(row["t"], ts, track_row, risk)
        values.append(update["ttc_scale_s"])
    return values


def _warning_counts(pred: list[float | None], gt: list[float | None], threshold: float) -> dict:
    tp = fp = fn = tn = 0
    for predicted, truth in zip(pred, gt, strict=True):
        truth_pos = truth is not None and truth <= threshold
        pred_pos = predicted is not None and predicted <= threshold
        if truth_pos and pred_pos:
            tp += 1
        elif pred_pos and not truth_pos:
            fp += 1
        elif truth_pos and not pred_pos:
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    if precision is None or recall is None or (precision + recall) == 0:
        f1 = None if precision is None else 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": recall, "f1": f1}


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return float(sum(values) / len(values))


def _cue_value(row: dict, cue: str) -> float | None:
    if cue == "phone":
        return row["phone_m"]
    if cue == "size":
        return row["size_m"]
    if cue == "fused":
        return row["fused_m"]
    raise ValueError(cue)


def summarize_mode(track_rows: list[tuple[dict, list[dict]]], cue: str, window: int) -> dict:
    """cue is phone, size, or fused. size/fused rows come from a pc_fusion prediction."""
    per_group_bin: dict[str, dict[str, list[float]]] = {}
    abstain = 0
    n_frames = 0
    ttc_pred_all: list[float | None] = []
    ttc_gt_all: list[float | None] = []
    scale_all: list[float | None] = []
    per_track = []
    flicker_num = 0
    flicker_den = 0
    head_hit = 0
    head_n = 0
    for track, rows in track_rows:
        n_frames += len(rows)
        abstain += sum(1 for row in rows if _cue_value(row, cue) is None)
        values = [_absrel(_cue_value(row, cue), row["gt_range_m"]) for row in rows]
        finite = [value for value in values if value is not None]
        group = track.get("group") or "unknown"
        per_track.append({
            "track_id": track["track_id"],
            "group": group,
            "absrel": _mean(finite),
            "absrel_0_40": _mean([
                value for value, row in zip(values, rows, strict=True)
                if value is not None and 0.0 < row["gt_range_m"] <= 40.0
            ]),
            "n": len(finite),
        })
        bucket = per_group_bin.setdefault(group, {name: [] for name, _, _ in BINS})
        bucket.setdefault("all", [])
        for value, row in zip(values, rows, strict=True):
            if value is None:
                continue
            bucket["all"].append(value)
            name = _range_bin(row["gt_range_m"])
            if name is not None:
                bucket[name].append(value)
        pred_ttc = _ttc_series([row["t"] for row in rows], [_cue_value(row, cue) for row in rows], window)
        gt_ttc = _ttc_series([row["t"] for row in rows], [row["gt_range_m"] for row in rows], window)
        scale = _scale_ttc(str(track["track_id"]), rows)
        ttc_pred_all.extend(pred_ttc)
        ttc_gt_all.extend(gt_ttc)
        scale_all.extend(scale)
        labels = [row["prior_group"] for row in rows]
        if len(labels) >= 2:
            flicker_den += len(labels) - 1
            flicker_num += sum(left != right for left, right in zip(labels, labels[1:]))
        for row in rows:
            if row["group"] not in ("box_truck", "container_rig"):
                continue
            head_n += 1
            if row["prior_group"] == row["group"]:
                head_hit += 1
        per_track[-1]["ttc_abs"] = [
            abs(pred - truth) for pred, truth in zip(pred_ttc, gt_ttc, strict=True)
            if pred is not None and truth is not None
        ]
        per_track[-1]["warn_pred"] = pred_ttc
        per_track[-1]["warn_gt"] = gt_ttc
        per_track[-1]["scale_pred"] = scale
    absrel = {}
    for group, bins in per_group_bin.items():
        absrel[group] = {
            name: {"n": len(vals), "absrel": _mean(vals)}
            for name, vals in bins.items()
        }
    pairs = [
        (pred, truth) for pred, truth in zip(ttc_pred_all, ttc_gt_all, strict=True)
        if pred is not None and truth is not None
    ]
    scale_pairs = [
        (pred, truth) for pred, truth in zip(scale_all, ttc_gt_all, strict=True)
        if pred is not None and truth is not None
    ]
    return {
        "n_frames": n_frames,
        "n_tracks": len(track_rows),
        "abstention_rate": (abstain / n_frames) if n_frames else None,
        "absrel": absrel,
        "ttc_distance": {
            "mae_s": _mean([abs(pred - truth) for pred, truth in pairs]),
            "n": len(pairs),
            "warning": {str(thr): _warning_counts(ttc_pred_all, ttc_gt_all, thr) for thr in WARN_S},
        },
        "ttc_scale": {
            "mae_s": _mean([abs(pred - truth) for pred, truth in scale_pairs]),
            "n": len(scale_pairs),
            "warning": {str(thr): _warning_counts(scale_all, ttc_gt_all, thr) for thr in WARN_S},
        },
        "flicker_rate": (flicker_num / flicker_den) if flicker_den else None,
        "head_accuracy": (head_hit / head_n) if head_n else None,
        "per_track": per_track,
    }


def bootstrap_mean_diff(per_track_diff: list[float], *, n_boot: int = 2000, seed: int = 17) -> dict:
    arr = np.asarray(per_track_diff, dtype=float)
    if arr.size == 0:
        return {"n_tracks": 0, "mean": None, "ci95": None, "n_boot": n_boot, "seed": seed}
    rng = np.random.default_rng(seed)
    if arr.size == 1:
        point = float(arr[0])
        return {"n_tracks": 1, "mean": point, "ci95": [point, point], "n_boot": n_boot, "seed": seed}
    draws = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[draws].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return {
        "n_tracks": int(arr.size),
        "mean": float(arr.mean()),
        "ci95": [float(low), float(high)],
        "n_boot": n_boot,
        "seed": seed,
    }


def _track_map(summary: dict) -> dict[str, dict]:
    return {row["track_id"]: row for row in summary["per_track"]}


def _aligned_diff(left: dict, right: dict, field: str, *, group: str | None = None) -> list[float]:
    diffs = []
    right_map = _track_map(right)
    for row in left["per_track"]:
        if group is not None and row["group"] != group:
            continue
        other = right_map.get(row["track_id"])
        if other is None or row.get(field) is None or other.get(field) is None:
            continue
        diffs.append(float(row[field]) - float(other[field]))
    return diffs


def _resample_f1_diff(summary_p0: dict, summary_p1: dict, threshold: str, *, n_boot: int, seed: int) -> dict:
    rows0 = summary_p0["per_track"]
    map1 = _track_map(summary_p1)
    usable = [row for row in rows0 if row["track_id"] in map1 and row.get("warn_gt")]
    if not usable:
        return {"n_tracks": 0, "mean": None, "ci95": None, "n_boot": n_boot, "seed": seed}

    def f1_of(indexes: np.ndarray) -> float | None:
        tp0 = fp0 = fn0 = tp1 = fp1 = fn1 = 0
        thr = float(threshold)
        for index in indexes:
            base = usable[int(index)]
            other = map1[base["track_id"]]
            for pred, truth in zip(base["warn_pred"], base["warn_gt"], strict=True):
                truth_pos = truth is not None and truth <= thr
                pred_pos = pred is not None and pred <= thr
                if truth_pos and pred_pos:
                    tp0 += 1
                elif pred_pos:
                    fp0 += 1
                elif truth_pos:
                    fn0 += 1
            for pred, truth in zip(other["warn_pred"], other["warn_gt"], strict=True):
                truth_pos = truth is not None and truth <= thr
                pred_pos = pred is not None and pred <= thr
                if truth_pos and pred_pos:
                    tp1 += 1
                elif pred_pos:
                    fp1 += 1
                elif truth_pos:
                    fn1 += 1
        def f1(tp, fp, fn):
            if tp + fn == 0:
                return None
            precision = tp / (tp + fp) if (tp + fp) else 0.0
            recall = tp / (tp + fn) if (tp + fn) else 0.0
            if precision + recall == 0:
                return 0.0
            return 2 * precision * recall / (precision + recall)
        a, b = f1(tp0, fp0, fn0), f1(tp1, fp1, fn1)
        if a is None or b is None:
            return None
        return b - a  # P1 - P0; positive means P1 better

    point = f1_of(np.arange(len(usable)))
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        indexes = rng.integers(0, len(usable), size=len(usable))
        value = f1_of(indexes)
        if value is not None:
            draws.append(value)
    if not draws or point is None:
        return {"n_tracks": len(usable), "mean": point, "ci95": None, "n_boot": n_boot, "seed": seed}
    low, high = np.quantile(np.asarray(draws, dtype=float), [0.025, 0.975])
    return {"n_tracks": len(usable), "mean": float(point), "ci95": [float(low), float(high)], "n_boot": n_boot, "seed": seed}


def _ci_positive(block: dict | None) -> bool:
    if not block or not block.get("ci95"):
        return False
    return float(block["ci95"][0]) > 0.0


def _ci_not_strictly_negative(block: dict | None) -> bool:
    """Pass when the CI includes 0 or lies above 0. Undefined CI counts as unchanged."""
    if not block or block.get("mean") is None:
        return True
    if not block.get("ci95"):
        return True
    return float(block["ci95"][1]) >= 0.0


def apply_decision(size_boot_container: dict, fused_p0: dict, fused_p1: dict, ttc_boot: dict, f1_boots: dict, scale_boot: dict, oracle_size: float | None, p1_size: float | None) -> dict:
    """Fixed E1 rule. Positive AbsRel bootstrap is AbsRel(P0) - AbsRel(P1). Positive F1 bootstrap is F1(P1) - F1(P0)."""
    box_p0 = (((fused_p0.get("absrel") or {}).get("box_truck") or {}).get("0-20") or {})
    box_p1 = (((fused_p1.get("absrel") or {}).get("box_truck") or {}).get("0-20") or {})
    # 0-40 m is the union of the 0-20 and 20-40 bins, computed by the caller into key "0-40" when present.
    b0 = ((fused_p0.get("absrel") or {}).get("box_truck") or {}).get("0-40")
    b1 = ((fused_p1.get("absrel") or {}).get("box_truck") or {}).get("0-40")
    if b0 is None:
        b0 = box_p0
        b1 = box_p1
    not_worse = (
        b0 is not None and b1 is not None
        and b0.get("absrel") is not None and b1.get("absrel") is not None
        and float(b1["absrel"]) <= float(b0["absrel"]) + 1e-12
    )
    checks = {
        "container_size_cue_improves_ci_gt_0": _ci_positive(size_boot_container),
        "box_fused_0_40_not_worse": bool(not_worse),
        "ttc_mae_not_worse": _ci_not_strictly_negative(ttc_boot),
        "warning_f1_1_5_not_worse": _ci_not_strictly_negative(f1_boots.get("1.5")),
        "warning_f1_3_0_not_worse": _ci_not_strictly_negative(f1_boots.get("3.0")),
        "scale_ttc_mae_unchanged_or_better": _ci_not_strictly_negative(scale_boot),
    }
    bottleneck = False
    if oracle_size is not None and p1_size is not None and p1_size > 0:
        bottleneck = (p1_size - oracle_size) >= 0.05 and oracle_size <= 0.8 * p1_size
    adopt = all(checks[key] for key in (
        "container_size_cue_improves_ci_gt_0",
        "box_fused_0_40_not_worse",
        "ttc_mae_not_worse",
        "warning_f1_1_5_not_worse",
        "warning_f1_3_0_not_worse",
    ))
    return {"adopt_split_prior": adopt, "checks": checks, "subtype_head_bottleneck": bottleneck}


def _absrel_0_40(summary: dict, group: str) -> dict:
    rows = []
    for track in summary["per_track"]:
        if track["group"] == group and track.get("absrel_0_40") is not None:
            rows.append(track["absrel_0_40"])
    # Frame-pooled 0-40 is stored by rebuilding from bins if the caller filled "0-40".
    block = ((summary.get("absrel") or {}).get(group) or {})
    a = block.get("0-20") or {}
    b = block.get("20-40") or {}
    n = int(a.get("n") or 0) + int(b.get("n") or 0)
    if n == 0:
        pooled = None
    else:
        pooled = (
            float(a["absrel"]) * int(a.get("n") or 0) + float(b["absrel"]) * int(b.get("n") or 0)
        ) / n
    summary.setdefault("absrel", {}).setdefault(group, {})["0-40"] = {"n": n, "absrel": pooled}
    return {"n_tracks": len(rows), "mean_of_track_means": _mean(rows)}


def study_condition(tracks: list[dict], camera: dict, priors: dict, *, cue: str, box_key: str = "box_xyxy", prob_key: str = "subtype_probs", window: int = 10, n_boot: int = 2000, seed: int = 17, modes: tuple[str, ...] = PRIOR_MODES) -> dict:
    frozen = load_thresholds()
    split_thr = experiment_thresholds(frozen)
    mode_rows = {}
    summaries = {}
    for mode in modes:
        thr = frozen if mode == "P1-production" else split_thr
        predict_cue = "phone" if cue == "phone" else "pc_fusion"
        packed = []
        for track in tracks:
            rows = predict_ranges(track, camera, priors, mode, thr, cue=predict_cue, box_key=box_key, prob_key=prob_key)
            packed.append((track, rows))
        mode_rows[mode] = packed
        metric_cue = "phone" if cue == "phone" else "size"
        summaries[mode] = {
            "size_or_phone": summarize_mode(packed, metric_cue, window),
        }
        if cue == "pc_fusion":
            summaries[mode]["fused"] = summarize_mode(packed, "fused", window)
            _absrel_0_40(summaries[mode]["fused"], "box_truck")
            _absrel_0_40(summaries[mode]["size_or_phone"], "box_truck")
        else:
            _absrel_0_40(summaries[mode]["size_or_phone"], "box_truck")
    size0 = summaries["P0"]["size_or_phone"]
    size1 = summaries["P1"]["size_or_phone"]
    container_boot = bootstrap_mean_diff(
        _aligned_diff(size0, size1, "absrel", group="container_rig"), n_boot=n_boot, seed=seed,
    )
    ttc_diff = []
    map1 = _track_map(size1)
    for row in size0["per_track"]:
        other = map1.get(row["track_id"])
        if other is None or not row.get("ttc_abs") or not other.get("ttc_abs"):
            continue
        ttc_diff.append(_mean(row["ttc_abs"]) - _mean(other["ttc_abs"]))
    ttc_boot = bootstrap_mean_diff([v for v in ttc_diff if v is not None], n_boot=n_boot, seed=seed)
    f1_boots = {
        "1.5": _resample_f1_diff(size0, size1, "1.5", n_boot=n_boot, seed=seed),
        "3.0": _resample_f1_diff(size0, size1, "3.0", n_boot=n_boot, seed=seed),
    }
    scale_diff = []
    for row in size0["per_track"]:
        other = map1.get(row["track_id"])
        if other is None:
            continue
        # Scale TTC does not use the prior; the diff is a sanity check.
        left = row["scale_pred"]
        right = other["scale_pred"]
        gaps = [
            abs(a - g) - abs(b - g)
            for a, b, g in zip(left, right, row["warn_gt"], strict=True)
            if a is not None and b is not None and g is not None
        ]
        if gaps:
            scale_diff.append(_mean(gaps))
    scale_boot = bootstrap_mean_diff([v for v in scale_diff if v is not None], n_boot=n_boot, seed=seed)
    if cue == "pc_fusion":
        fused0 = summaries["P0"]["fused"]
        fused1 = summaries["P1"]["fused"]
        decision_size = container_boot
        decision_ttc = ttc_boot
        decision_f1 = f1_boots
        # Distance-TTC for the rule is the fused range, which is what pc_fusion would warn on.
        fused_ttc_diff = []
        fmap = _track_map(fused1)
        for row in fused0["per_track"]:
            other = fmap.get(row["track_id"])
            if other is None or not row.get("ttc_abs") or not other.get("ttc_abs"):
                continue
            fused_ttc_diff.append(_mean(row["ttc_abs"]) - _mean(other["ttc_abs"]))
        decision_ttc = bootstrap_mean_diff([v for v in fused_ttc_diff if v is not None], n_boot=n_boot, seed=seed)
        decision_f1 = {
            "1.5": _resample_f1_diff(fused0, fused1, "1.5", n_boot=n_boot, seed=seed),
            "3.0": _resample_f1_diff(fused0, fused1, "3.0", n_boot=n_boot, seed=seed),
        }
    else:
        fused0 = {"absrel": {"box_truck": {}}}
        fused1 = fused0
        decision_size = container_boot
        decision_ttc = ttc_boot
        decision_f1 = f1_boots
    p1_all = ((size1.get("absrel") or {}).get("container_rig") or {}).get("all", {}).get("absrel")
    oracle_all = ((summaries["P1-oracle"]["size_or_phone"].get("absrel") or {}).get("container_rig") or {}).get("all", {}).get("absrel") if "P1-oracle" in summaries else None
    decision = apply_decision(decision_size, fused0 if cue == "pc_fusion" else size0, fused1 if cue == "pc_fusion" else size1, decision_ttc, decision_f1, scale_boot, oracle_all, p1_all)
    if cue == "phone":
        # Phone has no contact cue. The fused clause is not applicable; do not adopt from phone alone.
        decision = {
            **decision,
            "adopt_split_prior": False,
            "note": "phone cue has no fused range; adopt_split_prior is decided on pc_fusion only",
        }
    public = {}
    for mode, summary in summaries.items():
        public[mode] = {}
        for key, block in summary.items():
            public[mode][key] = {k: v for k, v in block.items() if k != "per_track"}
    return {
        "cue": cue,
        "box_key": box_key,
        "modes": public,
        "bootstrap": {
            "absrel_p0_minus_p1_container_size": container_boot,
            "ttc_mae_p0_minus_p1": decision_ttc,
            "warning_f1_p1_minus_p0": decision_f1,
            "scale_ttc_mae_p0_minus_p1": scale_boot,
        },
        "decision": decision,
    }


def load_kitti_tracking_trucks(tracking_root: Path) -> dict | None:
    """Build P0 tracks from KITTI Tracking label_02 if the 3D columns are present.

    The repo's trackeval_kitti.py writes dummy 3D (-1000) and does not read range.
    This reader uses the official label columns (bbox + location z) when the files exist.
    Returns None if the training labels are not on disk.
    """
    root = Path(tracking_root)
    label_dir = root / "training" / "label_02"
    calib_dir = root / "training" / "calib"
    if not label_dir.is_dir():
        return None
    tracks: dict[tuple[str, str], dict] = {}
    n = 0
    for label_path in sorted(label_dir.glob("*.txt")):
        seq = label_path.stem
        fy, cx, cy = 721.5377, 609.5593, 172.854
        calib = calib_dir / f"{seq}.txt"
        if calib.is_file():
            for line in calib.read_text(encoding="utf-8").splitlines():
                if line.startswith("P2:"):
                    vals = [float(v) for v in line.split()[1:]]
                    fy = vals[5]
                    cx = vals[2]
                    cy = vals[6]
                    break
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 17 or parts[2] != "Truck":
                continue
            frame = int(parts[0])
            track_id = parts[1]
            x1, y1, x2, y2 = (float(parts[i]) for i in (6, 7, 8, 9))
            # h, w, l, x, y, z, rot — z is camera-forward range
            z = float(parts[15])
            if z <= 0 or x2 <= x1 or y2 <= y1:
                continue
            key = (seq, track_id)
            bucket = tracks.setdefault(key, {"track_id": f"kitti_{seq}_{track_id}", "group": "box_truck", "frames": []})
            bucket["frames"].append({
                "t": frame / 10.0,
                "gt_range_m": z,
                "box_xyxy": [x1, y1, x2, y2],
                "yaw_deg": 0.0,
            })
            n += 1
        # camera of the last sequence is representative; per-seq fy is applied below via frame camera override
        _ = (fy, cx, cy)
    if not tracks:
        return {"n_boxes": 0, "tracks": [], "note": "KITTI Tracking labels found but no Truck rows"}
    # Use each sequence's own fy by storing it on the track from a second pass.
    for label_path in sorted(label_dir.glob("*.txt")):
        seq = label_path.stem
        fy, cx, cy, width, height = 721.5377, 609.5593, 172.854, 1242, 375
        calib = calib_dir / f"{seq}.txt"
        if calib.is_file():
            for line in calib.read_text(encoding="utf-8").splitlines():
                if line.startswith("P2:"):
                    vals = [float(v) for v in line.split()[1:]]
                    fy, cx, cy = vals[5], vals[2], vals[6]
                if line.startswith("S_rect") or line.startswith("S2:"):
                    nums = [int(float(v)) for v in line.split()[1:]]
                    if len(nums) >= 2:
                        width, height = nums[0], nums[1]
        for (seq_id, _), track in tracks.items():
            if seq_id == seq:
                track["fy"] = fy
                track["cx"] = cx
                track["cy"] = cy
                track["image_width"] = width
                track["image_height"] = height
    return {"n_boxes": n, "n_tracks": len(tracks), "tracks": list(tracks.values())}


def evaluate_kitti_p0(tracking_root: Path, prior: dict) -> dict | None:
    loaded = load_kitti_tracking_trucks(tracking_root)
    if loaded is None:
        return None
    if not loaded["tracks"]:
        return {"n": 0, "absrel": None, "note": loaded.get("note")}
    # KITTI z is camera range, so bumper offset is 0. Group every track as box_truck
    # (KITTI has no trailer class). One camera per sequence: evaluate per fy group.
    by_cam: dict[tuple, list] = {}
    for track in loaded["tracks"]:
        key = (track.get("fy"), track.get("cx"), track.get("cy"), track.get("image_width"), track.get("image_height"))
        by_cam.setdefault(key, []).append(track)
    absrels = []
    n = 0
    priors = {"P0": prior, "box_truck": prior, "container_rig": prior}
    thr = experiment_thresholds()
    for key, group_tracks in by_cam.items():
        fy, cx, cy, width, height = key
        camera = {
            "fx": fy, "fy": fy, "cx": cx, "cy": cy,
            "image_width": int(width), "image_height": int(height),
            "camera_height_m": 1.65, "camera_pitch_deg": 0.0,
            "bumper_offset_m": 0.0, "bbox_sigma_px": PHONE_BBOX_SIGMA_PX,
        }
        for track in group_tracks:
            rows = predict_ranges(track, camera, priors, "P0", thr, cue="pc_fusion", box_key="box_xyxy", prob_key="subtype_probs")
            for row in rows:
                value = _absrel(row["size_m"], row["gt_range_m"])
                if value is not None:
                    absrels.append(value)
                    n += 1
    return {
        "n": n,
        "n_tracks": loaded["n_tracks"],
        "absrel_size_p0": _mean(absrels),
        "note": "KITTI Tracking label_02 Truck rows; trackeval_kitti.py does not expose range, so this uses the label z column. No trailer class, P0 only. camera height 1.65 m is the KITTI nominal, pitch 0.",
    }


def strip_for_json(value):
    if isinstance(value, dict):
        return {k: strip_for_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [strip_for_json(v) for v in value]
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return round(value, 6)
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracks", type=Path, required=True)
    parser.add_argument("--priors", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--kitti", type=Path, default=None)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")
    blob = json.loads(args.tracks.read_text(encoding="utf-8"))
    prior_blob = json.loads(args.priors.read_text(encoding="utf-8"))
    p0 = prior_blob["priors"]["P0"]
    p1 = prior_blob["priors"]["P1"]
    priors_pc = {
        "P0": p0,
        "box_truck": p1["box_truck"],
        "container_rig": p1["container_rig"],
        "heavy_truck": PHONE_HEAVY_TRUCK,
    }
    priors_phone = {
        "P0": PHONE_CLASS_TRUCK,
        "box_truck": p1["box_truck"],
        "container_rig": p1["container_rig"],
        "heavy_truck": PHONE_HEAVY_TRUCK,
    }
    camera = blob["camera"]
    tracks = blob["tracks"]
    report = {
        "schema": "e1-results-v1",
        "phone_prior": {"class_truck": PHONE_CLASS_TRUCK, "heavy_truck": PHONE_HEAVY_TRUCK, "bumper_m": PHONE_BUMPER_DEFAULT_M},
        "conditions": {},
    }
    for cue, priors in (("phone", priors_phone), ("pc_fusion", priors_pc)):
        for box_key, prob_key, tag in (
            ("box_xyxy", "subtype_probs", "oracle_box"),
            ("box_xyxy_det", "subtype_probs_det", "detector_box"),
        ):
            if not any(frame.get(box_key) for track in tracks for frame in track["frames"]):
                continue
            report["conditions"][f"{cue}__{tag}"] = study_condition(
                tracks, camera, priors, cue=cue, box_key=box_key, prob_key=prob_key,
            )
    if args.kitti:
        report["kitti_p0"] = evaluate_kitti_p0(args.kitti, p0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(strip_for_json(report), indent=1), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
