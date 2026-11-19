"""Pre-registered predictor v2 (predictor_v2_spec.json): far-field UFLD boundary fit + causal boundary-identity tracker.

Inference input = onboard RGB + timestamp + side + tracker state only.
Commands: features --capture C --out F | fit --features F --labels L --out PROFILE | evaluate --features F --labels L --profile P --out M
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import predictor_ch as v1  # noqa: E402  (same frozen UFLD, CameraProfile, scorer)
from adas_baselines.lane.intrusion import project_image_points_to_ground  # noqa: E402

SPEC = json.loads((HERE / "predictor_v2_spec.json").read_text(encoding="utf-8"))
WHEEL_X, CONTACT_Y = 1.25, 0.715
X_MIN, X_MAX = 3.0, 40.0
GATE0, GATE_RATE, MAX_COAST_NS = 0.40, 0.50, 1_500_000_000
EGO_SLOT = {"left": 1, "right": 2}


def slot_wheel_y(slots: dict) -> dict[int, float]:
    """y (metres, RIGHT positive) of each detected UFLD slot boundary extrapolated to the wheel x."""
    out = {}
    for slot, pts in slots.items():
        try:
            g = project_image_points_to_ground(pts, v1.CAMERA)
        except Exception:
            g = []
            for p in pts:  # keep the points that do hit the ground
                try:
                    g.extend(project_image_points_to_ground([p], v1.CAMERA))
                except Exception:
                    pass
        g = np.asarray([(x, -y) for x, y, _ in g if X_MIN <= x <= X_MAX], float)  # repo y is LEFT positive
        if len(g) < 3:
            continue
        deg = 2 if len(g) >= 6 else 1
        coef = np.polyfit(g[:, 0], g[:, 1], deg)
        out[slot] = float(np.polyval(coef, WHEEL_X))
    return out


class Tracker:
    def __init__(self, side: str):
        self.side, self.value, self.t_last = side, None, None

    def update(self, slot_y: dict[int, float], ts: int) -> tuple[float | None, list[str]]:
        if self.value is None:
            if EGO_SLOT[self.side] in slot_y:
                self.value, self.t_last = slot_y[EGO_SLOT[self.side]], ts
                return self.value, []
            return None, ["TRACKER_NOT_INITIALISED"]
        dt = (ts - self.t_last) / 1e9
        if not slot_y:
            return None, ["NO_LANE_DETECTED"]
        best = min(slot_y.values(), key=lambda y: abs(y - self.value))
        if abs(best - self.value) <= GATE0 + GATE_RATE * dt:
            self.value, self.t_last = best, ts
            return best, []
        return None, ["BOUNDARY_IDENTITY_LOST" if ts - self.t_last > MAX_COAST_NS else "NO_SLOT_IN_GATE"]


def feature_of(boundary_y: float, side: str) -> float:
    sign = 1.0 if side == "right" else -1.0
    cy = CONTACT_Y * sign
    return (cy - boundary_y) * sign  # > 0: contact centre beyond the tracked boundary


class OnboardPredictorV2:
    def __init__(self, profile: dict, ufld=None):
        self.p, self.ufld, self.tr = profile, ufld or v1.UfldSlots(), None

    def reset(self, side: str) -> None:
        self.tr = Tracker(side)

    def step(self, onboard_rgb: np.ndarray, timestamp_ns: int, side: str) -> dict:
        if self.tr is None or self.tr.side != side:
            self.tr = Tracker(side)
        y, reasons = self.tr.update(slot_wheel_y(self.ufld.slots(onboard_rgb)), timestamp_ns)
        return decide(self.p, None if y is None else feature_of(y, side), reasons)


def decide(profile: dict, feature, reasons) -> dict:
    if feature is None:
        return {"label": "unknown", "value": None, "reason_codes": list(reasons) or ["NO_FEATURE"]}
    return {"label": "crossed" if feature >= profile["threshold_m"] else "not_crossed", "value": feature, "reason_codes": []}


def cmd_features(a) -> None:
    root = HERE / a.capture
    rep = json.loads((root / "capture_report.json").read_text(encoding="utf-8"))
    ufld = v1.UfldSlots()
    eps = []
    for ep in rep["episodes"]:
        rows = []
        for fr in ep["frames"]:
            p = root / fr["paths"]["onboard"]
            if "onboard" not in p.parts or v1.sha(p) != fr["sha256"]["onboard"]:
                raise PermissionError("onboard frames only, hash-checked")
            rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
            rows.append({"index": fr["index"], "timestamp_ns": fr["timestamp_ns"],
                         "slot_wheel_y": {str(k): v for k, v in slot_wheel_y(ufld.slots(rgb)).items()}})
        eps.append({"episode_id": ep["episode_id"], "side": ep["side"], "route": ep["route"], "maneuver": ep["maneuver"], "frames": rows})
        print(ep["episode_id"], sum(bool(r["slot_wheel_y"]) for r in rows), "/", len(rows), flush=True)
    out = Path(a.out)
    if out.exists():
        raise SystemExit("exists")
    out.write_text(json.dumps({"schema": "quan-onboard-features-v2", "spec_sha256": v1.sha(HERE / "predictor_v2_spec.json"),
                               "onnx_sha256": v1.sha(v1.ONNX), "capture_report_sha256": v1.sha(root / "capture_report.json"),
                               "episodes": eps}, indent=1) + "\n", encoding="utf-8")


def run(profile: dict, feats: dict) -> dict:
    out = {}
    for ep in feats["episodes"]:
        tr = Tracker(ep["side"])
        for r in ep["frames"]:
            y, reasons = tr.update({int(k): v for k, v in r["slot_wheel_y"].items()}, r["timestamp_ns"])
            out[(ep["episode_id"], r["index"])] = decide(profile, None if y is None else feature_of(y, ep["side"]), reasons)
    return out


def cmd_fit(a) -> None:
    feats = json.loads(Path(a.features).read_text(encoding="utf-8"))
    labels = json.loads(Path(a.labels).read_text(encoding="utf-8"))
    if any(not e["episode_id"].startswith("development__") for e in labels["episodes"]):
        raise SystemExit("fit is Town04 development only")
    vals = [d["value"] for d in run({"threshold_m": 0.0}, feats).values() if d["value"] is not None]
    grid = np.round(np.linspace(min(vals), max(vals), 600), 4)
    cands = []
    for t in grid:
        s = v1.score(run({"threshold_m": float(t)}, feats), labels)
        cands.append((s["f1"], -abs(float(t)), float(t), s))
    f1, _, t, s = max(cands)
    prof = {"schema": "quan-onboard-crossing-profile-v2", "status": "frozen", "frozen_utc": datetime.now(timezone.utc).isoformat(),
            "variant": SPEC["single_variant"], "threshold_m": t, "town04": s, "spec_sha256": v1.sha(HERE / "predictor_v2_spec.json"),
            "model": {"onnx": str(v1.ONNX), "sha256": v1.sha(v1.ONNX)}, "camera": v1.CAMERA.to_dict(), "mount": v1.OC,
            "tracker": {"gate0_m": GATE0, "gate_rate_mps": GATE_RATE, "max_coast_ns": MAX_COAST_NS, "x_range_m": [X_MIN, X_MAX]},
            "fit_data": {"labels_sha256": v1.sha(Path(a.labels)), "features_sha256": v1.sha(Path(a.features))},
            "predictor_sha256": v1.sha(Path(__file__)), "evaluation_routes_used": False}
    out = Path(a.out)
    if out.exists():
        raise SystemExit("frozen profile exists")
    out.write_text(json.dumps(prof, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"threshold_m": t, **{k: s[k] for k in ("coverage", "f1", "precision", "recall", "stay_fp_rate")}}, indent=1))
    print("profile_sha256", v1.sha(out))


def cmd_evaluate(a) -> None:
    feats = json.loads(Path(a.features).read_text(encoding="utf-8"))
    labels = json.loads(Path(a.labels).read_text(encoding="utf-8"))
    prof = json.loads(Path(a.profile).read_text(encoding="utf-8"))
    if prof.get("status") != "frozen":
        raise SystemExit("profile not frozen")
    pred = run(prof, feats)
    res = {"all": v1.score(pred, labels)}
    for key in ("side", "route", "maneuver"):
        for val in sorted({e[key] for e in labels["episodes"]}):
            res[f"{key}={val}"] = v1.score(pred, {"episodes": [e for e in labels["episodes"] if e[key] == val]})
    delays = []
    for e in labels["episodes"]:
        if e["first_hit_frame"] is not None:
            ph = next((f["index"] for f in e["frames"] if pred[(e["episode_id"], f["index"])]["label"] == "crossed"), None)
            delays.append({"episode": e["episode_id"], "label_first_hit": e["first_hit_frame"], "pred_first_hit": ph,
                           "delay_frames": None if ph is None else ph - e["first_hit_frame"]})
    o = Path(a.out)
    if o.exists():
        raise SystemExit("metrics exist")
    o.write_text(json.dumps({"schema": "quan-onboard-crossing-metrics-v2", "profile_sha256": v1.sha(Path(a.profile)),
                             "labels_sha256": v1.sha(Path(a.labels)), "strata": res, "first_hit_delay": delays,
                             "predictions": {f"{k[0]}#{k[1]}": v for k, v in pred.items()}}, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: {m: (round(v, 4) if isinstance(v, float) else v) for m, v in s.items() if m in ("coverage", "f1", "stay_fp_rate")} for k, s in res.items()}, indent=1))
    print("delays", [d["delay_frames"] for d in delays])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("features"); f.add_argument("--capture", required=True); f.add_argument("--out", required=True)
    t = sub.add_parser("fit"); t.add_argument("--features", required=True); t.add_argument("--labels", required=True); t.add_argument("--out", required=True)
    e = sub.add_parser("evaluate")
    for k in ("--features", "--labels", "--profile", "--out"):
        e.add_argument(k, required=True)
    a = ap.parse_args()
    {"features": cmd_features, "fit": cmd_fit, "evaluate": cmd_evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
