"""Lane G1 with the app_fps_protocol_v1 tolerance (gates.lane_G1_tolerant), next to the strict G1 of e5_phone_bench.score_lane.

An image matches when (a) phone and PC replica have the same number of lanes, (b) every lane is paired (Hungarian on mean |dx|
over shared rows, scripts/validation/phone_parity.match_lanes) with mean |dx| <= 5 px at the 1640x590 output scale, and (c) the
paired lanes' valid-row counts (points per lane) differ by <= 2 row anchors. Strict G1 = equal count and mean |dx| <= 2 px.

  python scripts/phone/lane_g1_tolerant.py --phone <results.json> --replica <replica_lane.json> --set <culane_val330> --out <json>
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "validation"))
import phone_parity as pp  # noqa: E402

TOL_PX = 5.0
TOL_ROWS = 2
GATE = 0.95
N_SET, WARMUP = 330, 30   # e5_phone_bench.py


def image_match(phone_lanes, replica_lanes, tol_px=TOL_PX, tol_rows=TOL_ROWS) -> dict:
    """Strict and tolerant verdicts for one image."""
    from scipy.optimize import linear_sum_assignment
    import numpy as np
    strict = pp.match_lanes(phone_lanes, replica_lanes)
    strict_ok = len(phone_lanes) == len(replica_lanes) and strict["matched"] == len(replica_lanes)
    if len(phone_lanes) != len(replica_lanes):
        return {"strict": strict_ok, "tolerant": False, "why": "count"}
    if not replica_lanes:
        return {"strict": strict_ok, "tolerant": True, "why": ""}
    n = len(replica_lanes)
    cost = np.full((n, n), 1e9)
    for i in range(n):
        for j in range(n):
            c = pp.lane_pair_cost(phone_lanes[i], replica_lanes[j])
            cost[i, j] = c if np.isfinite(c) else 1e9
    ri, cj = linear_sum_assignment(cost)
    for i, j in zip(ri, cj):
        if cost[i, j] > tol_px:
            return {"strict": strict_ok, "tolerant": False, "why": "dx"}
        if abs(len(phone_lanes[i]) - len(replica_lanes[j])) > tol_rows:
            return {"strict": strict_ok, "tolerant": False, "why": "rows"}
    return {"strict": strict_ok, "tolerant": True, "why": ""}


def score(phone: dict, replica: dict, ids: list) -> dict:
    pb = {x["id"]: x for x in phone["items"]}
    rb = {x["id"]: x for x in replica["items"]}
    res = [image_match(pb[i]["lane_clrnet"]["lanes"], rb[i]["lane_clrnet"]["lanes"]) for i in ids]
    n = len(res)
    strict = sum(r["strict"] for r in res) / n
    tol = sum(r["tolerant"] for r in res) / n
    why = {}
    for r in res:
        if not r["tolerant"]:
            why[r["why"]] = why.get(r["why"], 0) + 1
    return {"images": n, "strict_all_lanes_match_rate": strict, "tolerant_match_rate": tol, "tolerant_fail_reasons": why,
            "tolerance": {"mean_abs_dx_px": TOL_PX, "row_count_diff": TOL_ROWS}, "gate": GATE,
            "pass_strict": strict >= GATE, "pass_tolerant": tol >= GATE}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phone", type=Path, required=True)
    ap.add_argument("--replica", type=Path, required=True)
    ap.add_argument("--set", type=Path, required=True, help="bench culane set folder (manifest.json)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    items = json.loads((a.set / "manifest.json").read_text())["items"]
    ids = [x["id"] for x in items[WARMUP:N_SET]]   # same scored slice as e5_phone_bench.scored
    r = score(json.loads(a.phone.read_text()), json.loads(a.replica.read_text()), ids)
    r.update({"phone": str(a.phone), "replica": str(a.replica), "phone_sha256": pp.sha256_file(a.phone),
              "replica_sha256": pp.sha256_file(a.replica)})
    a.out.write_text(json.dumps(r, indent=1))
    print(json.dumps({k: r[k] for k in ("images", "strict_all_lanes_match_rate", "tolerant_match_rate", "tolerant_fail_reasons")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
