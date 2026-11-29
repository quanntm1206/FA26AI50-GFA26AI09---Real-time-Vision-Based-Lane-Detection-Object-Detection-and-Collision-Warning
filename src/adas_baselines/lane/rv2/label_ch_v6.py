"""Phase C labeler v5 = label_rule_v5.json: multi-camera ground-plane same-boundary labels (third-person + near-wheel).

Every roadline run centre (every 2nd row) from the outer, inner and third label cameras is back-projected to the vehicle
ground plane (rigid simulated mounts), a quadratic boundary y(x) is found by RANSAC, tracked over frames, and compared
with the front-wheel contact (1.25, +-0.715). Reads only *_sem/ images; never sealed_oracle/.
Usage: python label_ch_v5.py --capture dev_town04_v3 --name dev_town04_v5
"""
# Vendored by scripts/lane/vendor_rv2.py from ch_near_wheel_pipeline_20261002/label_ch_v6.py (sha256 44a7cfc35ff60882d835cb8ceeab396dd9c2cd07e9c90050fa7d8b38ec13b313).
# Only imports and the HERE anchor were rewritten; logic is unchanged. Do not edit by hand - re-vendor.

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from .paths import art  # noqa: E402  (rv2 vendoring)
HERE = art("ch_near_wheel_pipeline_20261002")  # rv2 vendoring: original artifact location
RULE = json.loads((HERE / "label_rule_v6.json").read_text(encoding="utf-8"))
import os
PROTO_FILE = os.environ.get("CH_PROTOCOL", "protocol_ch_v3.json")
PROTO = json.loads((HERE / PROTO_FILE).read_text(encoding="utf-8"))["capture"]
SB = RULE["same_boundary_model"]
CAMS = {"outer": ("label_camera", "label_sem"), "inner": ("label_camera_inner", "inner_sem"), "third": ("label_camera_third", "third_sem")}
W, H = 1024, 768


def focal(m: dict) -> float:
    return W / (2 * math.tan(math.radians(m["fov"]) / 2))


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def mount(key: str, side: str) -> dict:
    m = dict(PROTO[key]["right"])
    m["fov"] = float(PROTO[key]["fov_deg"])
    if side == "left":
        m["y"], m["yaw"] = -m["y"], -m["yaw"]
    return m


def axes(pitch: float, yaw: float):
    p, y = math.radians(pitch), math.radians(yaw)
    fwd = np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), math.sin(p)])
    right = np.array([-math.sin(y), math.cos(y), 0.0])
    up = np.array([-math.sin(p) * math.cos(y), -math.sin(p) * math.sin(y), math.cos(p)])
    return fwd, right, up


def backproject(m: dict, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    fwd, right, up = axes(m["pitch"], m["yaw"])
    F = focal(m)
    d = fwd[None] + ((u - W / 2) / F)[:, None] * right[None] - ((v - H / 2) / F)[:, None] * up[None]
    o = np.array([m["x"], m["y"], m["z"]])
    t = -o[2] / d[:, 2]
    ok = t > 0
    pts = o[None] + t[:, None] * d
    return pts[ok, :2]


def project(m: dict, p) -> tuple[float, float]:
    fwd, right, up = axes(m["pitch"], m["yaw"])
    d = np.asarray(p, float) - np.array([m["x"], m["y"], m["z"]])
    x = d @ fwd
    F = focal(m)
    return float(W / 2 + F * (d @ right) / x), float(H / 2 - F * (d @ up) / x)


def self_check() -> None:
    for side, cy in (("right", 0.715), ("left", -0.715)):
        m = mount("label_camera", side)
        u, v = project(m, (1.25, cy, 0.0))
        g = backproject(m, np.array([u]), np.array([v]))[0]
        if abs(g[0] - 1.25) > 1e-6 or abs(g[1] - cy) > 1e-6:
            raise SystemExit(f"geometry self-check failed {side}: {g}")
    ref = next(r for r in json.loads((HERE.parent / "cf_near_wheel_capture_20261002" / "static_projection_v4.json")
                                     .read_text(encoding="utf-8"))["rows"] if r["mount"] == "front_low_out")
    u, v = project(mount("label_camera", "right"), (1.25, 0.715, 0.0))
    if abs(u - ref["landmarks"]["front_wheel_contact"]["pixel_xy"][0]) > 0.5:
        raise SystemExit("projection disagrees with locked static_projection_v4")


def read_tags(path: Path) -> np.ndarray:
    if "sealed_oracle" in path.parts:
        raise PermissionError("labeler must not read sealed oracle data")
    t = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if t is None or t.ndim != 2:
        raise ValueError(f"bad semantic image {path}")
    return t


def stripe_points(tags: np.ndarray, m: dict) -> np.ndarray:
    sub = tags[::3, ::3] == 24
    vs, us = np.nonzero(sub)
    if us.size == 0:
        return np.zeros((0, 2))
    return backproject(m, us.astype(float) * 3.0, vs.astype(float) * 3.0)


def fit_lines(pts: np.ndarray, rng) -> list[dict]:
    lines, remaining = [], pts
    for _ in range(SB["max_lines"]):
        if len(remaining) < SB["min_inliers"]:
            break
        X = np.stack([np.ones(len(remaining)), remaining[:, 0], remaining[:, 0] ** 2], 1)
        best = None
        for _ in range(SB["iterations"]):
            idx = rng.choice(len(remaining), 3, replace=False)
            try:
                c = np.linalg.solve(X[idx], remaining[idx, 1])
            except np.linalg.LinAlgError:
                continue
            inl = np.abs(X @ c - remaining[:, 1]) <= SB["inlier_tol_m"]
            if best is None or inl.sum() > best.sum():
                best = inl
        if best is None or best.sum() < SB["min_inliers"]:
            break
        Xi, yi = X[best], remaining[best, 1]
        c, *_ = np.linalg.lstsq(Xi, yi, rcond=None)
        lines.append({"coef": c, "X": Xi, "y": yi, "x": remaining[best, 0]})
        remaining = remaining[~best]
    return lines


def line_at(line: dict, x0: float) -> tuple[float, float]:
    c, Xi, yi = line["coef"], line["X"], line["y"]
    std = float(np.sqrt(((yi - Xi @ c) ** 2).sum() / max(1, len(yi) - 3)))
    a0 = np.array([1.0, x0, x0 * x0])
    lev = float(a0 @ np.linalg.pinv(Xi.T @ Xi) @ a0)
    return float(a0 @ c), max(std, 0.01) * math.sqrt(1.0 + lev)


def label_episode(root: Path, ep: dict) -> list[dict]:
    side = ep["side"]
    sign = 1.0 if side == "right" else -1.0
    cx, cy = RULE["contact_x_m"], RULE["contact_y_m"][side]
    mounts = {c: mount(k, side) for c, (k, _) in CAMS.items()}
    rng = np.random.default_rng(SB["seed"])
    prev_y = None
    out = []
    for fr in ep["frames"]:
        pts = []
        for cam, (_, d) in CAMS.items():
            p = root / fr["paths"][d]
            if sha(p) != fr["sha256"][d]:
                raise ValueError(f"hash mismatch {p}")
            pts.append(stripe_points(read_tags(p), mounts[cam]))
        P = np.concatenate(pts) if pts else np.zeros((0, 2))
        x0, x1 = RULE["region"]["x_m"]
        P = P[(P[:, 0] >= x0) & (P[:, 0] <= x1) & (np.abs(P[:, 1] - cy) <= RULE["region"]["abs_dy_from_contact_m_max"])]
        rec = {"index": fr["index"], "timestamp_ns": fr["timestamp_ns"], "points": int(len(P))}
        cands = []
        for ln in fit_lines(P, rng):
            if SB["require_inliers_ahead_and_behind_contact_x"] and not (ln["x"].min() < cx < ln["x"].max()):
                continue
            yb, unc = line_at(ln, cx)
            cands.append((yb, unc, len(ln["y"])))
        chosen = None
        if prev_y is None:
            outside = [c for c in cands if (c[0] - cy) * sign > 0]
            if outside:
                chosen = min(outside, key=lambda c: abs(c[0] - cy))
        else:
            near = [c for c in cands if abs(c[0] - prev_y) <= 0.5]
            if near:
                chosen = min(near, key=lambda c: abs(c[0] - prev_y))
        if chosen is None:
            out.append({**rec, "label": "unknown", "reason_codes": ["NO_TRACKED_SAME_BOUNDARY"]})
            continue
        yb, unc, n = chosen
        prev_y = yb
        margin = (cy - yb) * sign
        rec.update(boundary_y_m=round(yb, 4), uncertainty_m=round(unc, 4), margin_m=round(margin, 4), inliers=n)
        if unc > RULE["unknown_if_uncertainty_m_gt"]:
            out.append({**rec, "label": "unknown", "reason_codes": ["BOUNDARY_FIT_UNCERTAIN"]})
        elif abs(margin) < unc:
            out.append({**rec, "label": "unknown", "reason_codes": ["MARGIN_WITHIN_UNCERTAINTY"]})
        else:
            out.append({**rec, "label": "crossed" if margin > 0 else "not_crossed", "reason_codes": []})
    return out


def events(labels: list[str]) -> dict:
    first = next((i for i, l in enumerate(labels) if l == "crossed"), None)
    ret = next((i for i in range(first, len(labels)) if labels[i] == "not_crossed"), None) if first is not None else None
    return {"first_hit_frame": first, "return_frame": ret}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--capture", type=Path, required=True)
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    self_check()
    root = HERE / a.capture
    out = HERE / f"labels_{a.name}.json"
    if out.exists():
        raise SystemExit("labels are immutable")
    report = json.loads((root / "capture_report.json").read_text(encoding="utf-8"))
    eps = []
    for ep in report["episodes"]:
        frames = label_episode(root, ep)
        eps.append({k: ep[k] for k in ("episode_id", "route", "side", "maneuver", "status")} |
                   {"frames": frames, **events([f["label"] for f in frames])})
    allf = [f for e in eps for f in e["frames"]]
    cov = sum(f["label"] != "unknown" for f in allf) / max(1, len(allf))
    doc = {"schema": "quan-near-wheel-labels-v6", "name": a.name, "created_utc": datetime.now(timezone.utc).isoformat(),
           "label_rule_sha256": sha(HERE / "label_rule_v6.json"), "labeler_sha256": sha(Path(__file__)),
           "protocol_sha256": sha(HERE / PROTO_FILE), "protocol_file": PROTO_FILE, "capture_report_sha256": sha(root / "capture_report.json"),
           "source": "label_sem + inner_sem + third_sem only; sealed_oracle unread", "human_verified": False,
           "frames": len(allf), "coverage": round(cov, 4), "episodes": eps}
    out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    lock = {"labels_path": str(out), "labels_sha256": sha(out), "locked_utc": datetime.now(timezone.utc).isoformat(),
            "note": "oracle audit allowed only after this lock exists"}
    (HERE / f"labels_{a.name}.lock.json").write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"frames": len(allf), "coverage": doc["coverage"], "labels_sha256": lock["labels_sha256"]}))


if __name__ == "__main__":
    main()
