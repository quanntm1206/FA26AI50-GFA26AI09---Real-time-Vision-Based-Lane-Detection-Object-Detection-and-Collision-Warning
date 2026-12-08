"""Check a phone run against the L1 rule: z_m from h_eff, lateral_m and in_path from h_lateral (protocol_e1c_corridor.json).

  python scripts/23_check_l1_frames.py outputs/<..._phone_...> [--h-lateral-from-h-eff]

Reads frames.jsonl + pipe_config.json of the run. Exit code 1 if any object breaks the rule. The app logs boxes rounded
to 0.1 px, so the tolerance follows that rounding. --h-lateral-from-h-eff checks logs of older runs, whose config has no
h_lateral (the same table was used for both).
"""

import argparse
import json
import sys
from pathlib import Path

BOX_DECIMAL_PX = 0.1  # MainActivity rounds logged boxes to 0.1 px
ABS_TOL = 1e-6


def check_object(o, c, h_lat, half_w):
    x1, y1, x2, y2 = o["box"]
    h = max(y2 - y1, 1.0)
    u = 0.5 * (x1 + x2)
    z = c["fy"] * c["h_eff"][o["cls"]] / h
    z_lat = c["fy"] * h_lat[o["cls"]] / h
    lat = (u - c["cx"]) * z_lat / c["fx"]
    tol_z = z * BOX_DECIMAL_PX / h + ABS_TOL
    tol_lat = abs(lat) * BOX_DECIMAL_PX / h + BOX_DECIMAL_PX * z_lat / c["fx"] + ABS_TOL
    return {
        "z_m": abs(o["z_m"] - z) > tol_z,
        "lateral_m": abs(o["lateral_m"] - lat) > tol_lat,
        "in_path": o["in_path"] != (abs(o["lateral_m"]) <= half_w),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run")
    ap.add_argument("--h-lateral-from-h-eff", action="store_true")
    args = ap.parse_args()
    run = Path(args.run)
    c = json.loads((run / "pipe_config.json").read_text(encoding="utf-8"))
    if args.h_lateral_from_h_eff:
        h_lat = c["h_eff"]
    elif "h_lateral" in c:
        h_lat = c["h_lateral"]
    else:
        sys.exit("pipe_config.json has no h_lateral: this run did not use L1")
    half_w = c["corridor"]["half_width_m"]
    bad = {"z_m": 0, "lateral_m": 0, "in_path": 0}
    n = 0
    for line in (run / "frames.jsonl").read_text(encoding="utf-8").splitlines():
        for o in json.loads(line)["objects"]:
            n += 1
            for k, v in check_object(o, c, h_lat, half_w).items():
                bad[k] += v
    print(json.dumps({"run": run.name, "objects": n, "violations": bad}))
    if n == 0 or any(bad.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
