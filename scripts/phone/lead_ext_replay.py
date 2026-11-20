"""Offline replay of the lead selection of a phone run with the amendment 7 candidates (app_fps_protocol_v1 amendment_7).

Mirror of AdasPipeline's lead path with lead=app, lead_debounce=off: LeadSelector.egoLaneFromUfld on the decision lanes (lane_source=last:
the lane result of metrics.csv lane_seq), LeadSelector.select (ego polygon, else the frame-fraction corridor) and LeadHold (phone path:
image-space release only). Modes:
  base  the app as built (interpX holds the top lane x above the lane);
  p1    lead_ext=on: a candidate with range <= 40 m above the top point of a boundary is tested against the straight line from that top
        point to the VP (bottom row at or above vp_y = outside); VP = (W/2, y_horizon*H);
  h1    horizon=vp: the horizon row of the frame-fraction corridor = the VP of the lane result (lanes.csv vp_x / vp_y), else y_horizon;
  p1h1  both (P1 extends toward the lanes.csv VP);
  p1b   amendment_7b: P1 + LeadHold uses the P1 extension for a held track <= 40 m + lanes with < 5 points ignored for the ego pair.
  l2    amendment_11 L2 (lead_hold_recheck=on): P1 + LeadHold uses the P1 extension for a held track <= 40 m (no 5-point rule).
--lanes-from OFFLINE_RUN.json (amendment_11 L1): the decision lanes of every lane result come from a lane_replay simulate offline_run.json
(matched by the lanes.csv video_ms) instead of lanes.csv; lane results without an offline item keep the lanes.csv lanes (counted).
Warnings: the lead's stage level (tracks.csv `level` of the lead track's row) with the amendment 6d on40 rule (range > 40 m or
range / ttc > 25 m/s -> 0); onsets = 0 -> >= 1 rises of the lead level. Parity: in base mode the replayed lead must equal the logged
is_lead on >= 99 % of the frames (amendment_7 evaluation), else the run is reported invalid.

  python scripts/phone/lead_ext_replay.py --run E:/adastest_data/runs/amend6c_20261120/P/F16_r1 --out out.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lead_debounce_replay import lead_switches  # noqa: E402

VEHICLE = {"car", "truck", "bus", "motorcycle", "bicycle", "rider", "pedestrian"}
Y_HORIZON_FRAC = 0.45
CORRIDOR_HALF_FRAC = 0.12
P1_MAX_RANGE_M = 40.0
GATE_RANGE_M = 40.0
GATE_CLOSING_MPS = 25.0
HOLD_S = 2.0
RANGE_JUMP = 0.3
WIDEN = 0.5
MODES = ("base", "p1", "h1", "p1h1", "p1b", "l2")
P1B_MIN_LANE_POINTS = 5


def interp_x(pts, y):
    """LeadSelector.interpX: linear between points, the end point's x outside the lane's rows."""
    if not pts:
        return None
    s = sorted(pts, key=lambda p: p[1])
    if y <= s[0][1]:
        return s[0][0]
    if y >= s[-1][1]:
        return s[-1][0]
    for (x0, y0), (x1, y1) in zip(s, s[1:]):
        if y0 <= y <= y1 and y1 > y0:
            return x0 + (y - y0) / (y1 - y0) * (x1 - x0)
    return None


def interp_x_ext(pts, y, vp):
    """P1: above the top point, the line from the top point to the VP; at or above the VP row: None (outside)."""
    s = sorted(pts, key=lambda p: p[1])
    xt, yt = s[0]
    if y >= yt:
        return interp_x(pts, y)
    vx, vy = vp
    if y <= vy or yt <= vy:
        return None
    return xt + (vx - xt) * (yt - y) / (yt - vy)


def ego_lane(lanes, w, h, min_points=2):
    """LeadSelector.egoLaneFromUfld (P1b: lanes with fewer than [min_points] points are ignored)."""
    if not lanes:
        return None
    lanes = [ln for ln in lanes if len(ln) >= min_points]
    by = h * 0.9
    cands = []
    for ln in lanes:
        if len(ln) < 2:
            continue
        x = interp_x(ln, by)
        cands.append((x, ln))
    if len(cands) < 2:
        return None
    cx = w / 2
    left = max((c for c in cands if c[0] <= cx), key=lambda c: c[0], default=None)
    right = min((c for c in cands if c[0] >= cx), key=lambda c: c[0], default=None)
    if left is None or right is None:
        return None
    return left[1], right[1]


def bottom(t):
    return (t["x1"] + t["x2"]) / 2, t["y2"]


def select(tracks, ego, w, h, mode, vp_lane):
    yh = Y_HORIZON_FRAC * h
    if mode in ("h1", "p1h1") and vp_lane is not None:
        yh = vp_lane[1]
    vp = (w / 2, Y_HORIZON_FRAC * h)
    if mode == "p1h1" and vp_lane is not None:
        vp = vp_lane
    cands = [t for t in tracks if t["cls"] in VEHICLE and t["range"] is not None]
    if not cands:
        return None

    def in_ego(t):
        if ego is None or len(ego[0]) < 2 or len(ego[1]) < 2:
            return False
        x, y = bottom(t)
        if mode in ("p1", "p1h1", "p1b", "l2") and t["range"] <= P1_MAX_RANGE_M:
            xl, xr = interp_x_ext(ego[0], y, vp), interp_x_ext(ego[1], y, vp)
        else:
            xl, xr = interp_x(ego[0], y), interp_x(ego[1], y)
        if xl is None or xr is None:
            return False
        return min(xl, xr) <= x <= max(xl, xr)

    def in_corr(t):
        x, y = bottom(t)
        half = CORRIDOR_HALF_FRAC * w * max((y - yh) / max(h - yh, 1.0), 0.0)
        return abs(x - w / 2) < half

    pool = [t for t in cands if in_ego(t)] or [t for t in cands if in_corr(t)]
    return min(pool, key=lambda t: t["range"]) if pool else None


class LeadHold:
    """LeadHold.kt, phone path (no relation / metre lateral)."""

    def __init__(self, ext_vp=None):
        self.ext_vp = ext_vp  # P1b: (W/2, y_horizon*H) -> the P1 extension for held tracks <= 40 m
        self.reset()

    def reset(self):
        self.tid = self.t = self.rng = None

    def update(self, sel, tracks, t_ns, ego):
        if sel is not None:
            self.tid, self.t, self.rng = sel["id"], t_ns, sel["range"]
            return sel
        if self.tid is None:
            return None
        held = next((t for t in tracks if t["id"] == self.tid), None)
        if held is None or (t_ns - self.t) / 1e9 > HOLD_S:
            self.reset()
            return None
        if ego is not None and not self._inside_widened(held, ego, self.ext_vp):
            self.reset()
            return None
        if held["range"] is not None and self.rng and abs(held["range"] - self.rng) / abs(self.rng) > RANGE_JUMP:
            self.reset()
            return None
        if held["range"] is not None:
            self.rng = held["range"]
        return held

    @staticmethod
    def _inside_widened(t, ego, ext_vp=None):
        if len(ego[0]) < 2 or len(ego[1]) < 2:
            return False
        x, y = bottom(t)
        if ext_vp is not None and t["range"] is not None and t["range"] <= P1_MAX_RANGE_M:
            xl, xr = interp_x_ext(ego[0], y, ext_vp), interp_x_ext(ego[1], y, ext_vp)
        else:
            xl, xr = interp_x(ego[0], y), interp_x(ego[1], y)
        if xl is None or xr is None:
            return False
        lo, hi = min(xl, xr), max(xl, xr)
        pad = WIDEN * (hi - lo) * 0.5
        return lo - pad <= x <= hi + pad


def _f(v):
    return float(v) if v not in ("", None) else None


def _parse(s):
    return [[tuple(float(v) for v in p.split(":")) for p in ln.split(";") if p] for ln in (s or "").split("|") if ln]


def load(run: Path, lanes_from: dict | None = None, stats: dict | None = None):
    """lanes_from: video_ms -> lanes string (lane_replay offline_run.json items) replacing the lanes.csv lanes (amendment_11 L1)."""
    lanes = {}
    lp = run / "lanes.csv"
    if lp.exists():
        for r in csv.DictReader(open(lp, newline="")):
            src = r["lanes"]
            if lanes_from is not None:
                key = int(float(r["video_ms"]))
                if key in lanes_from:
                    src = lanes_from[key]
                    if stats is not None:
                        stats["replaced"] = stats.get("replaced", 0) + 1
                elif stats is not None:
                    stats["kept"] = stats.get("kept", 0) + 1
            ls = _parse(src)
            vp = (float(r["vp_x"]), float(r["vp_y"])) if r.get("vp_x") else None
            lanes[int(r["seq"])] = (ls, vp, int(r["img_w"]), int(r["img_h"]))
    seq_of = {}
    for r in csv.DictReader(open(run / "metrics.csv", newline="")):
        if r.get("lane_seq"):
            seq_of[int(r["t_ns"])] = int(r["lane_seq"])
    frames = {}
    for r in csv.DictReader(open(run / "tracks.csv", newline="")):
        t_ns = int(r["t_ns"])
        fr = frames.setdefault(t_ns, {"t_ns": t_ns, "video_ms": _f(r["video_ms"]), "tracks": [], "logged_lead": None})
        tr = {"id": int(r["track_id"]), "cls": r["cls"], "x1": float(r["x1"]), "y1": float(r["y1"]), "x2": float(r["x2"]),
              "y2": float(r["y2"]), "range": _f(r["range_m"]), "ttc": _f(r["ttc_s"]), "level": int(r["level"] or 0)}
        fr["tracks"].append(tr)
        if r["is_lead"] == "1":
            fr["logged_lead"] = tr["id"]
    hl = json.loads((run / "headless.json").read_text(encoding="utf-8")) if (run / "headless.json").exists() else {}
    return [frames[k] for k in sorted(frames)], lanes, seq_of, hl


def gated_level(t):
    lv = t["level"]
    if lv >= 1:
        r, ttc = t["range"], t["ttc"]
        if r is None or r > GATE_RANGE_M or (ttc is not None and ttc > 0 and r / ttc > GATE_CLOSING_MPS) or (ttc is not None and ttc <= 0):
            return 0
    return lv


def replay(frames, lanes, seq_of, mode, w=None, h=None, lo_s=300.0, hi_s=900.0):
    hold = LeadHold((w / 2, Y_HORIZON_FRAC * h) if mode in ("p1b", "l2") else None)
    min_pts = P1B_MIN_LANE_POINTS if mode == "p1b" else 2
    leads, onsets, prev = [], [], 0
    agree = total = 0
    t_win, lead_win = [], []
    for fr in frames:
        seq = seq_of.get(fr["t_ns"])
        lr = lanes.get(seq) if seq is not None else None
        fw = lr[2] if lr else w
        fh = lr[3] if lr else h
        ego = ego_lane(lr[0], fw, fh, min_pts) if lr else None
        vp_lane = lr[1] if lr else None
        sel = select(fr["tracks"], ego, fw, fh, mode, vp_lane)
        lead = hold.update(sel, fr["tracks"], fr["t_ns"], ego)
        lid = lead["id"] if lead else None
        total += 1
        agree += int(lid == fr["logged_lead"])
        t = (fr["video_ms"] or 0) / 1000.0
        lv = gated_level(lead) if lead else 0
        if lv >= 1 and prev < 1 and lo_s <= t <= hi_s:
            onsets.append({"t_s": round(t, 2), "track": lid, "range_m": round(lead["range"], 1)})
        prev = lv
        if lo_s <= t <= hi_s:
            t_win.append(t)
            lead_win.append(lid)
        leads.append(lid)
    return {"mode": mode, "parity": agree / total if total else None, "frames": total, "onsets": onsets,
            "b2": lead_switches(lead_win, t_win)}, leads


def write_tracks(run: Path, leads, dst: Path):
    """tracks.csv copy with is_lead / level of the replayed lead (6d gate on the lead row), for kitti_replay_score.py."""
    dst.mkdir(parents=True, exist_ok=True)
    for f in run.iterdir():
        if f.is_file() and f.name != "tracks.csv":
            (dst / f.name).write_bytes(f.read_bytes())
    rows = list(csv.DictReader(open(run / "tracks.csv", newline="")))
    order, i, last = {}, -1, None
    for r in rows:
        if r["t_ns"] != last:
            i += 1
            last = r["t_ns"]
        order[id(r)] = i
    for r in rows:
        lid = leads[order[id(r)]]
        is_lead = lid is not None and int(r["track_id"]) == lid
        r["is_lead"] = "1" if is_lead else "0"
        if is_lead:
            t = {"level": int(r["level"] or 0), "range": _f(r["range_m"]), "ttc": _f(r["ttc_s"])}
            g = gated_level(t)
            if g == 0 and t["level"] >= 1:
                r["ttc_s"] = ""
            r["level"] = str(g)
    with open(dst / "tracks.csv", "w", newline="") as fo:
        wr = csv.DictWriter(fo, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, action="append", help="phone run dir (repeatable)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--from-s", type=float, default=300.0)
    ap.add_argument("--to-s", type=float, default=900.0)
    ap.add_argument("--write-tracks", default="", help="dir: write <mode>/<run name>/tracks.csv copies (KITTI scoring)")
    ap.add_argument("--lanes-from", default="", help="amendment_11 L1: lane_replay offline_run.json whose lanes replace lanes.csv (one --run)")
    a = ap.parse_args(argv)
    res = {"amendment": "amendment_7", "runs": {}}
    lanes_from = None
    if a.lanes_from:
        if len(a.run) != 1:
            raise SystemExit("--lanes-from needs exactly one --run")
        lanes_from = {int(it["video_ms"]): it["lanes"] for it in json.loads(Path(a.lanes_from).read_text(encoding="utf-8"))["items"]}
        res["lanes_from"] = a.lanes_from
    for rd in a.run:
        run = Path(rd)
        stats: dict = {}
        frames, lanes, seq_of, hl = load(run, lanes_from, stats)
        if lanes_from is not None:
            res["lanes_from_stats"] = stats
        w = hl.get("image_w") or 1242
        h = hl.get("image_h") or 375
        out = {}
        for m in a.modes.split(","):
            r, leads = replay(frames, lanes, seq_of, m, w, h, a.from_s, a.to_s)
            out[m] = r
            if a.write_tracks:
                write_tracks(run, leads, Path(a.write_tracks) / m / run.name)
            print(json.dumps({"run": run.name, "mode": m, "parity": round(r["parity"], 4), "onsets": [(o["t_s"], o["track"], o["range_m"])
                              for o in r["onsets"]], "b2_per_min": r["b2"]["lead_switches_per_min"]}), flush=True)
        res["runs"][str(run)] = out
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
