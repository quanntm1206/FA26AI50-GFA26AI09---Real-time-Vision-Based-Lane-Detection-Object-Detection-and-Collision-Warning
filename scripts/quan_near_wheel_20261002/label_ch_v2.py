"""Phase C labeler: crossed | not_crossed | unknown from the near-wheel label camera's rendered semantic tags.

Rule = protocol_ch_v1.json `label_rule` (locked before capture). Reads ONLY <episode>/label_sem/*.png; refuses any
path under sealed_oracle/. Writes labels_<name>.json once (no overwrite) + its SHA-256 lock file.
Usage: python label_ch.py --capture dev_town04_v1 --name dev_town04_v1
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
PROTOCOL = json.loads((HERE / "protocol_ch_v1.json").read_text(encoding="utf-8"))
RULE = json.loads((HERE / "label_rule_v2.json").read_text(encoding="utf-8"))  # v1 rule kept in protocol for v1 labels
PROJ = json.loads((HERE.parent / "cf_near_wheel_capture_20261002" / "static_projection_v4.json").read_text(encoding="utf-8"))
_RIGHT = next(r for r in PROJ["rows"] if r["mount"] == "front_low_out")["landmarks"]
W = PROTOCOL["capture"]["label_camera"]["width"]
CONTACT = {"right": tuple(_RIGHT["front_wheel_contact"]["pixel_xy"]),
           "left": (W - _RIGHT["front_wheel_contact"]["pixel_xy"][0], _RIGHT["front_wheel_contact"]["pixel_xy"][1])}
OUTSIDE_X = {"right": _RIGHT["outside_road_1m"]["pixel_xy"][0], "left": W - _RIGHT["outside_road_1m"]["pixel_xy"][0]}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_tags(path: Path) -> np.ndarray:
    if "sealed_oracle" in path.parts:
        raise PermissionError("labeler must not read sealed oracle data")
    tags = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if tags is None or tags.ndim != 2:
        raise ValueError(f"bad semantic image: {path}")
    return tags


def label_frame(tags: np.ndarray, side: str) -> dict:
    cx, cy = CONTACT[side]
    out_dir = 1.0 if OUTSIDE_X[side] > cx else -1.0
    v0 = int(round(cy))
    lo, hi = RULE["band_rows_around_contact"]
    rows, xs = [], []
    for v in range(max(0, v0 + lo), min(tags.shape[0], v0 + hi + 1)):
        cols = np.flatnonzero(tags[v] == RULE["stripe_tag"])
        if cols.size == 0:
            continue
        runs = np.split(cols, np.flatnonzero(np.diff(cols) > 1) + 1)
        centres = [float(r.mean()) for r in runs]
        rows.append(v)
        xs.append(min(centres, key=lambda c: abs(c - cx)))
    rec = {"stripe_rows": len(rows)}
    if len(rows) < RULE["min_rows_with_stripe"]:
        return {**rec, "label": "unknown", "reason_codes": ["STRIPE_NOT_OBSERVABLE"]}
    if RULE["require_rows_on_both_sides_of_contact"] and not (min(rows) < v0 < max(rows)):
        return {**rec, "label": "unknown", "reason_codes": ["NO_INTERPOLATION_SUPPORT"]}
    v = np.asarray(rows, float); x = np.asarray(xs, float)
    vbar = v.mean(); sxx = float(((v - vbar) ** 2).sum())
    b = float(((v - vbar) * (x - x.mean())).sum() / sxx) if sxx > 0 else 0.0
    a = float(x.mean() - b * vbar)
    resid = x - (a + b * v)
    std = float(np.sqrt((resid ** 2).sum() / max(1, len(v) - 2)))
    lev = 1.0 / len(v) + ((v0 - vbar) ** 2 / sxx if sxx > 0 else 0.0)
    unc = max(std, 1.0) * float(np.sqrt(1.0 + lev))
    x_hat = a + b * v0
    margin = (cx - x_hat) * out_dir  # > 0: contact centre is on the outside of the stripe centre = crossed
    rec.update(stripe_x_at_contact=round(x_hat, 2), uncertainty_px=round(unc, 3), margin_px=round(margin, 2))
    if unc > RULE["unknown_if_uncertainty_px_gt"]:
        return {**rec, "label": "unknown", "reason_codes": ["STRIPE_FIT_UNCERTAIN"]}
    if RULE["unknown_if_abs_margin_px_lt_uncertainty"] and abs(margin) < unc:
        return {**rec, "label": "unknown", "reason_codes": ["MARGIN_WITHIN_UNCERTAINTY"]}
    return {**rec, "label": "crossed" if margin > 0 else "not_crossed", "reason_codes": []}


def events(labels: list[str]) -> dict:
    first_hit = next((i for i, l in enumerate(labels) if l == "crossed"), None)
    ret = None
    if first_hit is not None:
        ret = next((i for i in range(first_hit, len(labels)) if labels[i] == "not_crossed"), None)
    return {"first_hit_frame": first_hit, "return_frame": ret}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--capture", type=Path, required=True)
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    cap_root = (HERE / a.capture) if not a.capture.is_absolute() else a.capture
    out = HERE / f"labels_{a.name}.json"
    if out.exists():
        raise SystemExit(f"{out.name} exists; labels are immutable")
    report = json.loads((cap_root / "capture_report.json").read_text(encoding="utf-8"))
    episodes = []
    for ep in report["episodes"]:
        frames = []
        for fr in ep["frames"]:
            p = cap_root / fr["paths"]["label_sem"]
            if sha(p) != fr["sha256"]["label_sem"]:
                raise ValueError(f"hash mismatch {p}")
            frames.append({"index": fr["index"], "timestamp_ns": fr["timestamp_ns"], **label_frame(read_tags(p), ep["side"])})
        episodes.append({k: ep[k] for k in ("episode_id", "route", "side", "maneuver", "status")} |
                        {"frames": frames, **events([f["label"] for f in frames])})
    allf = [f for e in episodes for f in e["frames"]]
    cov = sum(f["label"] != "unknown" for f in allf) / max(1, len(allf))
    doc = {"schema": "quan-near-wheel-labels-v2", "label_rule_sha256": sha(HERE / "label_rule_v2.json"), "name": a.name, "created_utc": datetime.now(timezone.utc).isoformat(),
           "protocol_sha256": sha(HERE / "protocol_ch_v1.json"), "labeler_sha256": sha(Path(__file__)),
           "capture_report_sha256": sha(cap_root / "capture_report.json"), "source": "label_sem only; sealed_oracle unread",
           "human_verified": False, "frames": len(allf), "coverage": round(cov, 4), "episodes": episodes}
    out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    lock = {"labels_path": str(out), "labels_sha256": sha(out), "locked_utc": datetime.now(timezone.utc).isoformat(),
            "note": "oracle audit allowed only after this lock exists"}
    (HERE / f"labels_{a.name}.lock.json").write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"frames": len(allf), "coverage": doc["coverage"], "labels_sha256": lock["labels_sha256"]}))


if __name__ == "__main__":
    main()
