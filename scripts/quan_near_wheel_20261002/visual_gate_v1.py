"""Quantitative visual gate for near-wheel mounts on the Town04 capture (Phase C step 1). Town04 only.

Criteria are written to visual_gate_criteria_v1.json BEFORE any image is read and are never changed afterwards:
  window = 41x41 px around the projected landmark (static_projection_v2.json, pinhole, protocol-locked)
  contact_observable : car(14) fraction in [0.05, 0.95] AND ground-class fraction >= 0.05 in the contact window
                       (the tire/ground boundary at the first front-wheel contact centre is in view)
  outside_clear      : car(14) fraction < 0.05 in the outside_road_1m window (paint beside the wheel not hidden)
  mount passes       : contact_observable AND outside_clear on >= 90 % of the 10 poses
  selection          : among passing mounts, highest mean ground fraction in the contact window
CARLA semantic tags: 1 road, 2 sidewalk, 10 terrain, 14 car, 24 roadline, 25 ground.
This is simulator geometry from the rendered semantic camera (label-tool view), never predictor input.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
PROJ = Path(r"E:/FA26AI71_Quan/artifacts/lane/intrusion_next/bj_near_wheel_runtime_view_preflight_20261001/static_projection_v2.json")
REPORT = HERE / "capture_v1" / "capture_report.json"
GROUND = (1, 2, 10, 24, 25)
HALF = 20
CRITERIA = {"window_px": 2 * HALF + 1, "contact_car_fraction": [0.05, 0.95], "contact_ground_min": 0.05,
            "outside_car_max": 0.05, "pass_rate_min": 0.90, "ground_tags": GROUND, "car_tag": 14,
            "selection": "highest mean contact-window ground fraction among passing mounts"}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def window(tags: np.ndarray, xy) -> np.ndarray | None:
    x, y = int(round(xy[0])), int(round(xy[1]))
    h, w = tags.shape
    if not (0 <= x < w and 0 <= y < h):
        return None
    return tags[max(0, y - HALF):y + HALF + 1, max(0, x - HALF):x + HALF + 1]


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--projection", type=Path, default=PROJ)
    ap.add_argument("--report", type=Path, default=REPORT)
    ap.add_argument("--out", default="visual_gate_v1.json")
    ap.add_argument("--side-landmark", default="outside_road_1m", help="v5 inner mounts: inside_road_1m (same criteria)")
    a = ap.parse_args()
    crit_path = HERE / "visual_gate_criteria_v1.json"
    if crit_path.exists():  # locked before the first gate run: must stay identical
        if json.loads(crit_path.read_text(encoding="utf-8")) != json.loads(json.dumps(CRITERIA)):
            raise SystemExit("criteria differ from the locked file; refusing")
    else:
        crit_path.write_text(json.dumps(CRITERIA, indent=2) + "\n", encoding="utf-8")
    if (HERE / a.out).exists():
        raise SystemExit(f"{a.out} exists; refusing to overwrite")
    proj = {r["mount"]: r["landmarks"] for r in json.loads(a.projection.read_text(encoding="utf-8"))["rows"]}
    report = json.loads(a.report.read_text(encoding="utf-8"))
    per_mount = defaultdict(list)
    for row in report["rows"]:
        tags = cv2.imread(str(HERE / row["paths"]["semantic"]), cv2.IMREAD_UNCHANGED)
        lm = proj[row["mount"]]
        cw = window(tags, lm["front_wheel_contact"]["pixel_xy"])
        ow = window(tags, lm[a.side_landmark]["pixel_xy"]) if lm[a.side_landmark]["pixel_xy"] else None
        rec = {"sample_id": row["sample_id"], "frame": row["frame"], "roadline_pixels": row["roadline_pixels"]}
        if cw is None:
            rec.update(contact_in_frame=False, contact_observable=False)
        else:
            car = float(np.mean(cw == 14)); ground = float(np.isin(cw, GROUND).mean())
            rec.update(contact_in_frame=True, contact_car_fraction=round(car, 4), contact_ground_fraction=round(ground, 4),
                       contact_observable=CRITERIA["contact_car_fraction"][0] <= car <= CRITERIA["contact_car_fraction"][1]
                       and ground >= CRITERIA["contact_ground_min"])
        if ow is None:
            rec.update(outside_in_frame=False, outside_clear=False)
        else:
            ocar = float(np.mean(ow == 14))
            rec.update(outside_in_frame=True, outside_car_fraction=round(ocar, 4), outside_clear=ocar < CRITERIA["outside_car_max"])
        rec["pass"] = bool(rec["contact_observable"] and rec["outside_clear"])
        per_mount[row["mount"]].append(rec)
    summary = {}
    for mount, recs in per_mount.items():
        rate = sum(r["pass"] for r in recs) / len(recs)
        g = [r.get("contact_ground_fraction", 0.0) for r in recs]
        summary[mount] = {"pass_rate": round(rate, 3), "passes": rate >= CRITERIA["pass_rate_min"],
                          "mean_contact_ground_fraction": round(float(np.mean(g)), 4),
                          "poses_with_roadline": sum(r["roadline_pixels"] > 0 for r in recs)}
    passing = [m for m, s in summary.items() if s["passes"]]
    selected = max(passing, key=lambda m: summary[m]["mean_contact_ground_fraction"]) if passing else None
    out = {"schema": "quan-near-wheel-visual-gate-v1", "map": "Town04_Opt", "town05_used": False,
           "criteria_path": str(crit_path), "criteria_sha256": sha(crit_path),
           "capture_report_sha256": sha(a.report), "projection_sha256": sha(a.projection),
           "summary": summary, "selected_mount": selected,
           "status": "visual_gate_pass" if selected else "visual_gate_no_go",
           "review": "automated semantic check + agent visual review of audit_v1/contact_sheet_v1.jpg; human_verified=false",
           "rows": dict(per_mount), "warning": "OFF"}
    (HERE / a.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("status", "selected_mount", "summary")}, indent=2))


if __name__ == "__main__":
    main()
