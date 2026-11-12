# vendored from FA26AI71-vision-adas@f4332e7:src/adas_baselines/lane/rv2/predictor_ch.py
"""Phase D/E in-car predictor: frozen UFLD-R18 ONNX + repo intrusion feature (+ one predefined temporal causal variant).

Inference input = onboard RGB frame + causal state ONLY (see OnboardPredictor.step). Label cameras, semantic/depth,
pose and labels are never passed to it; tests/test_predictor_leakage.py enforces this.
Commands:
  features --capture <dir> --out <features.json>          (run UFLD on onboard frames; per-frame feature)
  fit      --features <f.json> --labels <labels.json> --out profile_<name>.json   (Town04 only; freezes profile)
  evaluate --features <f.json> --labels <labels.json> --profile <profile.json> --out <metrics.json>
"""
# Vendored by scripts/lane/vendor_rv2.py from ch_near_wheel_pipeline_20261002/predictor_ch.py (sha256 61b5c25896c4d0528c3e03bfa1ce98451d0d56eaf3e8f7b3f33e464bc2ced3bd).
# Only imports and the HERE anchor were rewritten; logic is unchanged. Do not edit by hand - re-vendor.

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from .paths import art  # noqa: E402  (rv2 vendoring)
HERE = art("ch_near_wheel_pipeline_20261002")  # rv2 vendoring: original artifact location
REPO = Path(__file__).resolve().parents[4]  # rv2 vendoring: this checkout (was a hard-coded main-repo path)
sys.path.insert(0, str(REPO / "src"))
from adas_baselines.lane.intrusion import CameraProfile, VehicleProfile, estimate_ground_intrusion, project_image_points_to_ground  # noqa: E402

ONNX = Path(r"E:/FA26AI71_Quan/artifacts/lane/export/validation_review1/ufld_bestval_20260928_r4/ufld-r18.onnx")
PROTOCOL = json.loads((HERE / "protocol_ch_v4.json").read_text(encoding="utf-8"))
OC = PROTOCOL["capture"]["onboard_camera"]
SLOT = PROTOCOL["predictor"]["ego_boundary_slot"]
FX = OC["width"] / (2 * math.tan(math.radians(OC["fov_deg"]) / 2))
CAMERA = CameraProfile(camera_id="carla_onboard_1640x590_fov90", image_width=OC["width"], image_height=OC["height"],
                       fx=FX, fy=FX, cx=OC["width"] / 2, cy=OC["height"] / 2, distortion_coefficients=(),
                       camera_height_m=OC["z"], camera_pitch_deg=-OC["pitch"], camera_yaw_deg=0.0, camera_roll_deg=0.0,
                       camera_offset_from_vehicle_center_m=OC["x"], calibration_method="simulator_rig_known",
                       calibration_error=0.0)
# front-wheel contact line in repo vehicle frame (x fwd, y LEFT); the event is the first front tyre's contact centre
VEHICLE = VehicleProfile(vehicle_profile_id="audi_a2_front_contact", vehicle_width_m=1.79, vehicle_length_m=3.74,
                         camera_lateral_offset_m=0.0, front_axle_offset_m=1.25,
                         ego_footprint_polygon_m=((1.25, 0.715), (1.25, -0.715), (1.20, 0.0)))
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
TEMPORAL_N, TEMPORAL_MAX_AGE_NS = 3, 500_000_000


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class UfldSlots:
    def __init__(self):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name

    def slots(self, rgb: np.ndarray) -> dict[int, list[tuple[float, float]]]:
        h, w = rgb.shape[:2]
        x = cv2.resize(rgb, (800, 288)).astype(np.float32) / 255.0
        x = ((x - MEAN) / STD).transpose(2, 0, 1)[None]
        raw = self.sess.run(None, {self.inp: x})[0]
        raw = raw[0, :, ::-1, :].astype(np.float64)  # official UFLD CULane decoder (as adas_baselines.lane.demo_video)
        s = raw[:-1] - raw[:-1].max(axis=0, keepdims=True)
        p = np.exp(s); p /= p.sum(axis=0, keepdims=True)
        pos = np.sum(p * np.arange(1, 201)[:, None, None], axis=0)
        pos[np.argmax(raw, axis=0) == 200] = 0
        out = {}
        for slot in range(4):
            pts = []
            for row, loc in enumerate(pos[:, slot]):
                if loc <= 0:
                    continue
                xr = loc * (799.0 / 199.0) * 1640.0 / 800.0 - 1.0
                yr = float(590 - row * 20 - 1)
                pts.append((float(np.clip(xr / 1640.0 * w, 0, w - 1)), float(np.clip(yr / 590.0 * h, 0, h - 1))))
            if len(pts) > 2:
                out[slot] = pts
        return out


def frame_feature(slots: dict, side: str) -> dict:
    pts = slots.get(SLOT[side])
    if not pts:
        return {"feature": None, "reason_codes": ["EGO_BOUNDARY_NOT_DETECTED"]}
    try:
        ground = project_image_points_to_ground(pts, CAMERA)
    except Exception as exc:  # ray above horizon etc.
        return {"feature": None, "reason_codes": ["PROJECTION_FAILED"], "error": str(exc)[:120]}
    est = estimate_ground_intrusion(boundary_group_id="ego", side=side, lane_boundary_ground_points_m=ground,
                                    vehicle_profile=VEHICLE, method="calibrated_ipm", calibration_id=CAMERA.camera_id)
    return {"feature": est.signed_intrusion_m, "reason_codes": list(est.reason_codes)}


class OnboardPredictor:
    """Causal predictor. step() receives ONLY the onboard RGB image, its timestamp and the query side."""

    def __init__(self, profile: dict, ufld: UfldSlots | None = None):
        self.p = profile
        self.ufld = ufld or UfldSlots()
        self.hist: deque = deque()

    def reset(self) -> None:
        self.hist.clear()

    def step(self, onboard_rgb: np.ndarray, timestamp_ns: int, side: str) -> dict:
        f = frame_feature(self.ufld.slots(onboard_rgb), side)
        return decide(self.p, f["feature"], timestamp_ns, self.hist, f["reason_codes"])


def decide(profile: dict, feature, ts: int, hist: deque, reasons) -> dict:
    if feature is not None:
        hist.append((ts, feature))
    while hist and ts - hist[0][0] > TEMPORAL_MAX_AGE_NS:
        hist.popleft()
    if profile["variant"] == "baseline":
        value = feature
    else:
        vals = [v for _, v in list(hist)[-TEMPORAL_N:]]
        value = float(np.median(vals)) if vals else None
    if value is None:
        return {"label": "unknown", "value": None, "reason_codes": list(reasons) or ["NO_VALID_FEATURE"]}
    return {"label": "crossed" if value >= profile["threshold_m"] else "not_crossed", "value": value, "reason_codes": []}


def cmd_features(a) -> None:
    root = HERE / a.capture
    rep = json.loads((root / "capture_report.json").read_text(encoding="utf-8"))
    ufld = UfldSlots()
    eps = []
    for ep in rep["episodes"]:
        rows = []
        for fr in ep["frames"]:
            p = root / fr["paths"]["onboard"]
            if "onboard" not in p.parts:
                raise PermissionError("predictor may read onboard frames only")
            if sha(p) != fr["sha256"]["onboard"]:
                raise ValueError(f"hash mismatch {p}")
            rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
            rows.append({"index": fr["index"], "timestamp_ns": fr["timestamp_ns"], **frame_feature(ufld.slots(rgb), ep["side"])})
        eps.append({"episode_id": ep["episode_id"], "side": ep["side"], "route": ep["route"], "maneuver": ep["maneuver"], "frames": rows})
        print(ep["episode_id"], sum(r["feature"] is not None for r in rows), "/", len(rows), flush=True)
    out = Path(a.out)
    if out.exists():
        raise SystemExit("exists")
    out.write_text(json.dumps({"schema": "quan-onboard-features-v1", "onnx_sha256": sha(ONNX), "camera": CAMERA.to_dict(),
                               "vehicle": VEHICLE.to_dict(), "capture_report_sha256": sha(root / "capture_report.json"),
                               "episodes": eps}, indent=1) + "\n", encoding="utf-8")


def run_variant(profile: dict, feats: dict) -> dict[tuple[str, int], dict]:
    out = {}
    for ep in feats["episodes"]:
        hist: deque = deque()
        for r in ep["frames"]:
            out[(ep["episode_id"], r["index"])] = decide(profile, r["feature"], r["timestamp_ns"], hist, r["reason_codes"])
    return out


def score(pred: dict, labels: dict) -> dict:
    tp = fp = fn = tn = 0
    stay_n = stay_fp = 0
    covered = total = 0
    for e in labels["episodes"]:
        for f in e["frames"]:
            if f["label"] == "unknown":
                continue
            total += 1
            p = pred[(e["episode_id"], f["index"])]
            if p["label"] == "unknown":
                continue
            covered += 1
            yt, yp = f["label"] == "crossed", p["label"] == "crossed"
            tp += yt and yp; fp += (not yt) and yp; fn += yt and not yp; tn += (not yt) and not yp
            if e["maneuver"] == "stay":
                stay_n += 1; stay_fp += yp
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"coverage": covered / total if total else 0.0, "precision": prec, "recall": rec, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn, "stay_fp_rate": stay_fp / stay_n if stay_n else None,
            "labeled_frames": total, "covered_frames": covered}


def cmd_fit(a) -> None:
    feats = json.loads(Path(a.features).read_text(encoding="utf-8"))
    labels = json.loads(Path(a.labels).read_text(encoding="utf-8"))
    if "Town05" in json.dumps(labels.get("name", "")) or any("test__" in e["episode_id"] for e in labels["episodes"]):
        raise SystemExit("fit is Town04-only")
    vals = sorted({round(r["feature"], 3) for e in feats["episodes"] for r in e["frames"] if r["feature"] is not None})
    grid = sorted(set(np.round(np.linspace(min(vals), max(vals), 400), 3)) | set(vals)) if vals else [0.0]
    best = {}
    for variant in ("baseline", "temporal_causal"):
        cands = []
        for t in grid:
            s = score(run_variant({"variant": variant, "threshold_m": float(t)}, feats), labels)
            cands.append((s["f1"], -abs(t), float(t), s))
        f1, _, t, s = max(cands)
        best[variant] = {"threshold_m": t, "town04": s}
    chosen = max(best, key=lambda v: best[v]["town04"]["f1"])
    profile = {"schema": "quan-onboard-crossing-profile-v1", "status": "frozen",
               "frozen_utc": datetime.now(timezone.utc).isoformat(), "variant": chosen,
               "threshold_m": best[chosen]["threshold_m"], "unknown_rule": "no ego-boundary feature (baseline) / no valid feature within 0.5 s (temporal)",
               "temporal": {"n_last_valid": TEMPORAL_N, "max_age_ns": TEMPORAL_MAX_AGE_NS},
               "model": {"onnx": str(ONNX), "sha256": sha(ONNX)}, "camera": CAMERA.to_dict(), "mount": OC,
               "vehicle": VEHICLE.to_dict(), "feature": PROTOCOL["predictor"]["feature"],
               "ego_boundary_slot": SLOT, "fit_data": {"labels": a.labels, "labels_sha256": sha(Path(a.labels)),
               "features": a.features, "features_sha256": sha(Path(a.features))}, "town05_used": False,
               "variants_town04": best, "predictor_sha256": sha(Path(__file__))}
    out = Path(a.out)
    if out.exists():
        raise SystemExit("profile exists; frozen profiles are immutable")
    out.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"chosen": chosen, "threshold_m": profile["threshold_m"], **{k: v["town04"] for k, v in best.items()}}, indent=1))
    print("profile_sha256", sha(out))


def cmd_evaluate(a) -> None:
    feats = json.loads(Path(a.features).read_text(encoding="utf-8"))
    labels = json.loads(Path(a.labels).read_text(encoding="utf-8"))
    profile = json.loads(Path(a.profile).read_text(encoding="utf-8"))
    if profile.get("status") != "frozen":
        raise SystemExit("profile not frozen")
    pred = run_variant(profile, feats)
    strata = {"all": lambda e: True}
    for key in ("side", "route", "maneuver"):
        for val in sorted({e[key] for e in labels["episodes"]}):
            strata[f"{key}={val}"] = (lambda k, v: (lambda e: e[k] == v))(key, val)
    res = {}
    for name, fn in strata.items():
        sub = {"episodes": [e for e in labels["episodes"] if fn(e)]}
        res[name] = score(pred, sub)
    delays = []
    for e in labels["episodes"]:
        if e["first_hit_frame"] is None:
            continue
        p_hit = next((f["index"] for f in e["frames"] if pred[(e["episode_id"], f["index"])]["label"] == "crossed"), None)
        delays.append({"episode": e["episode_id"], "label_first_hit": e["first_hit_frame"], "pred_first_hit": p_hit,
                       "delay_frames": None if p_hit is None else p_hit - e["first_hit_frame"]})
    out = {"schema": "quan-onboard-crossing-metrics-v1", "profile_sha256": sha(Path(a.profile)),
           "labels_sha256": sha(Path(a.labels)), "features_sha256": sha(Path(a.features)), "strata": res,
           "first_hit_delay": delays, "predictions": {f"{k[0]}#{k[1]}": v for k, v in pred.items()}}
    o = Path(a.out)
    if o.exists():
        raise SystemExit("metrics exist")
    o.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: {m: (round(v, 4) if isinstance(v, float) else v) for m, v in s.items() if m in ("coverage", "f1", "precision", "recall", "stay_fp_rate")} for k, s in res.items()}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("features"); f.add_argument("--capture", required=True); f.add_argument("--out", required=True)
    t = sub.add_parser("fit"); t.add_argument("--features", required=True); t.add_argument("--labels", required=True); t.add_argument("--out", required=True)
    e = sub.add_parser("evaluate"); e.add_argument("--features", required=True); e.add_argument("--labels", required=True)
    e.add_argument("--profile", required=True); e.add_argument("--out", required=True)
    a = ap.parse_args()
    {"features": cmd_features, "fit": cmd_fit, "evaluate": cmd_evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
