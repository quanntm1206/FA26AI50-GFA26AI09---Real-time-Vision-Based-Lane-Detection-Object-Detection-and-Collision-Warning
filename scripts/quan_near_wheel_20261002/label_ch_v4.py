"""Phase C labeler v4 = label_rule_v4.json (same-boundary quadratic RANSAC across dash gaps). Derived from v3:: v2 per-camera rule on outer (front_low_out) and inner (front_low_in_c)
label cameras, combined by union with conflict -> unknown. Reads only label_sem/ and inner_sem/; never sealed_oracle/.
Usage: python label_ch_v3.py --capture dev_town04_v2 --name dev_town04_v3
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
RULE = json.loads((HERE / "label_rule_v4.json").read_text(encoding="utf-8"))
SB = RULE["same_boundary_model"]
CF = HERE.parent / "cf_near_wheel_capture_20261002"
W = 1024


def _proj(name: str, file: str) -> dict:
    rows = json.loads((CF / file).read_text(encoding="utf-8"))["rows"]
    return next(r for r in rows if r["mount"] == name)["landmarks"]


_OUT = _proj("front_low_out", "static_projection_v4.json")
_IN = _proj("front_low_in_c", "static_projection_v5.json")
# per camera: contact pixel and direction (+1/-1 in image x) that points to the OUTSIDE of the query-side wheel
CAMERAS = {
    "outer": {"dir": "label_sem", "right": (tuple(_OUT["front_wheel_contact"]["pixel_xy"]),
                                            1.0 if _OUT["outside_road_1m"]["pixel_xy"][0] > _OUT["front_wheel_contact"]["pixel_xy"][0] else -1.0)},
    "inner": {"dir": "inner_sem", "right": (tuple(_IN["front_wheel_contact"]["pixel_xy"]),
                                            -1.0 if _IN["inside_road_1m"]["pixel_xy"][0] > _IN["front_wheel_contact"]["pixel_xy"][0] else 1.0)},
}


def cam_geom(cam: str, side: str):
    (cx, cy), out_dir = CAMERAS[cam]["right"]
    return ((cx, cy), out_dir) if side == "right" else ((W - cx, cy), -out_dir)  # left camera is the mirror image


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_tags(path: Path) -> np.ndarray:
    if "sealed_oracle" in path.parts:
        raise PermissionError("labeler must not read sealed oracle data")
    tags = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if tags is None or tags.ndim != 2:
        raise ValueError(f"bad semantic image: {path}")
    return tags


def label_camera(tags: np.ndarray, contact, out_dir: float) -> dict:
    cx, cy = contact
    v0 = int(round(cy))
    rows, xs = [], []
    for v in range(tags.shape[0]):
        cols = np.flatnonzero(tags[v] == RULE["stripe_tag"])
        if cols.size == 0:
            continue
        runs = np.split(cols, np.flatnonzero(np.diff(cols) > 1) + 1)
        rows.append(v)
        xs.append(min((float(r.mean()) for r in runs), key=lambda c: abs(c - cx)))
    rec = {"stripe_rows": len(rows)}
    if len(rows) < SB["min_inliers"]:
        return {**rec, "label": "unknown", "reason_codes": ["STRIPE_NOT_OBSERVABLE"]}
    v = np.asarray(rows, float); x = np.asarray(xs, float)
    vs = (v - v0) / 100.0  # centred/scaled design for numerical stability; contact row -> 0
    A = np.stack([np.ones_like(vs), vs, vs ** 2], axis=1)
    rng = np.random.default_rng(SB["ransac_seed"])
    best = None
    for _ in range(SB["ransac_iterations"]):
        idx = rng.choice(len(v), 3, replace=False)
        try:
            coef = np.linalg.solve(A[idx], x[idx])
        except np.linalg.LinAlgError:
            continue
        inl = np.abs(A @ coef - x) <= SB["inlier_tol_px"]
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < SB["min_inliers"]:
        return {**rec, "label": "unknown", "reason_codes": ["NO_SAME_BOUNDARY_SUPPORT"]}
    vi = v[best]
    if SB["require_inliers_on_both_sides_of_contact"] and not (vi.min() < v0 < vi.max()):
        return {**rec, "inliers": int(best.sum()), "label": "unknown", "reason_codes": ["NO_INTERPOLATION_SUPPORT"]}
    Ai, xi = A[best], x[best]
    coef, *_ = np.linalg.lstsq(Ai, xi, rcond=None)
    resid = xi - Ai @ coef
    std = float(np.sqrt((resid ** 2).sum() / max(1, len(xi) - 3)))
    a0 = np.array([1.0, 0.0, 0.0])  # contact row in the centred design
    lev = float(a0 @ np.linalg.pinv(Ai.T @ Ai) @ a0)
    unc = max(std, 1.0) * float(np.sqrt(1.0 + lev))
    x_hat = float(coef[0])
    margin = (cx - x_hat) * out_dir
    rec.update(inliers=int(best.sum()), stripe_x_at_contact=round(x_hat, 2), uncertainty_px=round(unc, 3), margin_px=round(margin, 2))
    if unc > RULE["unknown_if_uncertainty_px_gt"]:
        return {**rec, "label": "unknown", "reason_codes": ["STRIPE_FIT_UNCERTAIN"]}
    if abs(margin) < unc:
        return {**rec, "label": "unknown", "reason_codes": ["MARGIN_WITHIN_UNCERTAINTY"]}
    return {**rec, "label": "crossed" if margin > 0 else "not_crossed", "reason_codes": []}


def combine(per: dict) -> dict:
    labs = {c: r["label"] for c, r in per.items() if r["label"] != "unknown"}
    if not labs:
        reasons = sorted({f"{c.upper()}_{x}" for c, r in per.items() for x in r["reason_codes"]})
        return {"label": "unknown", "reason_codes": reasons, "source": None}
    if len(set(labs.values())) > 1:
        return {"label": "unknown", "reason_codes": ["CAMERA_CONFLICT"], "source": "both"}
    return {"label": next(iter(labs.values())), "reason_codes": [], "source": "+".join(sorted(labs))}


def events(labels: list[str]) -> dict:
    first = next((i for i, l in enumerate(labels) if l == "crossed"), None)
    ret = next((i for i in range(first, len(labels)) if labels[i] == "not_crossed"), None) if first is not None else None
    return {"first_hit_frame": first, "return_frame": ret}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--capture", type=Path, required=True)
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    root = HERE / a.capture
    out = HERE / f"labels_{a.name}.json"
    if out.exists():
        raise SystemExit("labels are immutable")
    report = json.loads((root / "capture_report.json").read_text(encoding="utf-8"))
    eps = []
    for ep in report["episodes"]:
        frames = []
        for fr in ep["frames"]:
            per = {}
            for cam, key in (("outer", "label_sem"), ("inner", "inner_sem")):
                p = root / fr["paths"][key]
                if sha(p) != fr["sha256"][key]:
                    raise ValueError(f"hash mismatch {p}")
                contact, out_dir = cam_geom(cam, ep["side"])
                per[cam] = label_camera(read_tags(p), contact, out_dir)
            frames.append({"index": fr["index"], "timestamp_ns": fr["timestamp_ns"], **combine(per), "per_camera": per})
        eps.append({k: ep[k] for k in ("episode_id", "route", "side", "maneuver", "status")} |
                   {"frames": frames, **events([f["label"] for f in frames])})
    allf = [f for e in eps for f in e["frames"]]
    cov = sum(f["label"] != "unknown" for f in allf) / max(1, len(allf))
    doc = {"schema": "quan-near-wheel-labels-v4", "name": a.name, "created_utc": datetime.now(timezone.utc).isoformat(),
           "label_rule_sha256": sha(HERE / "label_rule_v4.json"), "labeler_sha256": sha(Path(__file__)),
           "protocol_sha256": sha(HERE / "protocol_ch_v2.json"), "capture_report_sha256": sha(root / "capture_report.json"),
           "source": "label_sem + inner_sem only; sealed_oracle unread", "human_verified": False,
           "frames": len(allf), "coverage": round(cov, 4), "episodes": eps}
    out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    lock = {"labels_path": str(out), "labels_sha256": sha(out), "locked_utc": datetime.now(timezone.utc).isoformat(),
            "note": "oracle audit allowed only after this lock exists"}
    (HERE / f"labels_{a.name}.lock.json").write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"frames": len(allf), "coverage": doc["coverage"], "labels_sha256": lock["labels_sha256"]}))


if __name__ == "__main__":
    main()
