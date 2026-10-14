"""Marking-type ground truth for H4 v2 (Town06).

Attribution: adapted from
E:/FA26AI71_Quan/artifacts/lane/intrusion_next/ec_rv3_h4_town06_20261003/gt_marking_v7.py
and du_town13x_oneshot_20261003/gt_marking_v6.py (same OpenDRIVE 5..25 m ahead rule).

Simulator label creation only (offline carla.Map + sealed_oracle road_s).
Usage: python gt_marking_h4v2.py --capture ROOT --protocol PROTO.json --split test --labels LABELS.json --out gt.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import carla

XODR = Path(r"E:/FA26AI71_Quan/tools/carla/0.9.16/CarlaUE4/Content/Carla/Maps/OpenDrive")
MAP = {m: f"{m}.xodr" for m in (
    "Town03_Opt", "Town04_Opt", "Town05_Opt", "Town07_Opt", "Town10HD_Opt",
    "Town01_Opt", "Town02_Opt", "Town01", "Town02", "Town06_Opt", "Town06",
)}
MAP["Town15"] = "../Town15/OpenDrive/Town15.xodr"
MAP["Town12"] = "../Town12/OpenDrive/Town12.xodr"
MAP["Town11"] = "../Town11/OpenDrive/Town11.xodr"
MAP["Town13"] = "../Town13/OpenDrive/Town13.xodr"
TYPE = {
    "Solid": ("solid", "single"),
    "SolidSolid": ("solid", "double"),
    "Broken": ("broken", "single"),
    "BrokenBroken": ("broken", "double"),
    "BrokenSolid": ("mixed", "double"),
    "SolidBroken": ("mixed", "double"),
}


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    for k in ("--capture", "--protocol", "--labels", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--split", required=True, choices=["development", "test"])
    a = ap.parse_args()
    root = Path(a.capture)
    rep = json.loads((root / "capture_report.json").read_text(encoding="utf-8"))
    proto = json.loads(Path(a.protocol).read_text(encoding="utf-8"))["capture"]
    routes = {r["name"]: r for r in proto["development_routes" if a.split == "development" else "test_routes"]}
    map_name = rep["map"].split("/")[-1]
    cmap = carla.Map(map_name, (XODR / MAP[map_name]).read_text(encoding="utf-8"))
    labels = json.loads(Path(a.labels).read_text(encoding="utf-8"))
    if labels["capture_report_sha256"] != sha(root / "capture_report.json"):
        raise SystemExit("labels/capture mismatch")
    known = {(e["episode_id"], f["index"]) for e in labels["episodes"] for f in e["frames"] if f["label"] != "unknown"}
    eps = []
    for ep in rep["episodes"]:
        r = routes[ep["route"]]
        rows = []
        for fr in ep["frames"]:
            o = json.loads((root / ep["episode_id"] / "sealed_oracle" / f"{fr['index']:03d}.json").read_text(encoding="utf-8"))
            gt, reason = None, None
            try:
                wp = cmap.get_waypoint_xodr(r["road_id"], r["lane_id"], float(o["road_s"]))
            except Exception:
                wp = None
            if wp is None:
                reason = "NO_ROUTE_WAYPOINT"
            else:
                seen = set()
                for d in range(5, 26):
                    nx = wp.next(float(d))
                    if not nx:
                        reason = "ROUTE_ENDS"
                        break
                    w = nx[0]
                    mk = w.left_lane_marking if ep["side"] == "left" else w.right_lane_marking
                    seen.add((str(mk.type), str(mk.color)))
                if reason is None:
                    if len(seen) != 1:
                        reason = "MIXED_MARKING_AHEAD"
                    else:
                        t, c = next(iter(seen))
                        t = str(t).split(".")[-1]
                        if t not in TYPE:
                            reason = f"EXCLUDED_TYPE_{t}"
                        else:
                            gt = {"type": TYPE[t][0], "multiplicity": TYPE[t][1], "color": c.lower(), "raw": t}
            if (ep["episode_id"], fr["index"]) not in known and gt is not None:
                gt, reason = None, "CROSSING_LABEL_UNKNOWN"
            rows.append({"index": fr["index"], "timestamp_ns": fr["timestamp_ns"], "gt": gt, "reason": reason})
        eps.append({"episode_id": ep["episode_id"], "route": ep["route"], "side": ep["side"], "maneuver": ep["maneuver"], "frames": rows})
    out = Path(a.out)
    if out.exists():
        raise SystemExit("exists")
    out.write_text(
        json.dumps(
            {
                "schema": "quan-marking-gt-v1",
                "map": map_name,
                "capture_report_sha256": sha(root / "capture_report.json"),
                "labels_sha256": sha(a.labels),
                "protocol_capture_sha256": sha(a.protocol),
                "builder_sha256": sha(Path(__file__)),
                "attribution": "gt_marking_v7.py / gt_marking_v6.py (Town13x definitions)",
                "episodes": eps,
            },
            indent=0,
        )
        + "\n",
        encoding="utf-8",
    )
    from collections import Counter
    c = Counter((f["gt"]["raw"], f["gt"]["color"]) if f["gt"] else f["reason"] for e in eps for f in e["frames"])
    print(dict(c))


if __name__ == "__main__":
    main()
