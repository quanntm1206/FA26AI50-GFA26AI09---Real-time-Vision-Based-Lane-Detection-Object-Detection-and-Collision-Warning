"""Ground-truth scorer for the oncoming / VN-mix CARLA captures (amendment 53 step 5).

GT per tick (actors.jsonl, onc_gt): threat_now = any non-ego actor with onc_gt.threat_at(horizon 3 s);
ttc_min = min onc_gt.ttc_geom over non-ego actors.

Onsets of a config = rising edges (0 -> >=1) of the lead level (max level over is_lead rows per video_ms of a warn_rules_replay
output; ticks without a lead row count as 0). An onset is correct when threat_now holds at some tick within +-0.3 s, else FALSE.
A threat event is a maximal run of ticks with threat_now. It is UNWARNABLE when ttc_min <= 1.5 s at its first tick (counted
separately, not in the miss denominator); otherwise it is MISSED when no onset lies in [start - 0.5 s, first t with ttc_min <= 1.5 s]
(the event end when ttc_min never reaches 1.5 s).

Configs: camera (replay output as is), camera_radar (replay output on fused runs, onsets additionally blocked by a radar gate),
oracle (onsets = rising edges of threat_now). Radar gates, evaluated on the lead row at the onset tick:
  oncoming: block when -radar_vr_mps > v_ego + m and radar_lat_m < -hw     (NaN never blocks)
  corridor: block when |radar_lat_m| > hw
Type of a false onset = cls of its lead row ("gt" for the oracle, "none" without a lead row); type of an event = base_type of
the actor with the smallest ttc at the event start.

Usage:
  python score_onc.py --cap <capture> --config oracle --out-dir <scores>
  python score_onc.py --cap <capture> --config camera --point base --runs <replay>/base --out-dir <scores>
  python score_onc.py --cap <capture> --config camera_radar --gate-sweep --runs <replay_on_fused> --out-dir <scores>
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import onc_gt  # noqa: E402
from radar_fuse import run_episode  # noqa: E402

HORIZON_S = 3.0
ONSET_TOL_S = 0.3
EARLY_S = 0.5
CRIT_TTC_S = 1.5
TICK_TOL_MS = 60.0
GATE_M = (1.0, 2.0, 4.0, 6.0)
GATE_HW = (1.0, 1.5)
GATE_SCENARIOS = ("ONC_PASS", "ONC_NARROW", "VN_MIX")
_EGO_KEYS = ("x", "y", "yaw_deg", "vx", "vy", "extent_x", "extent_y")


# --------------------------------------------------------------------------- ground truth
def _state(a: dict) -> dict:
    return {k: float(a[k]) for k in _EGO_KEYS}


def _may_reach(ego: dict, o: dict, horizon_s: float) -> bool:
    """Conservative range test: False only when the footprints cannot overlap within horizon_s."""
    d = math.hypot(o["x"] - ego["x"], o["y"] - ego["y"])
    vrel = math.hypot(o["vx"] - ego["vx"], o["vy"] - ego["vy"])
    r = math.hypot(ego["extent_x"], ego["extent_y"]) + math.hypot(o["extent_x"], o["extent_y"])
    return d <= vrel * horizon_s + r + 1e-6


FRONT_ONLY = False          # amendment 53 post-hoc option (--front-only): count only actors ahead, inside the camera half-FOV
FRONT_HALF_FOV_DEG = 45.0   # fx 640 on a 1280 px image -> +-45 deg


def _in_front(ego: dict, o: dict) -> bool:
    dx, dy = o["x"] - ego["x"], o["y"] - ego["y"]
    yaw = math.radians(ego["yaw_deg"])
    xr = dx * math.cos(yaw) + dy * math.sin(yaw)          # forward
    yr = -dx * math.sin(yaw) + dy * math.cos(yaw)         # left
    return xr > ego["extent_x"] and abs(math.degrees(math.atan2(yr, xr))) <= FRONT_HALF_FOV_DEG


def tick_gt(actors: list) -> tuple[bool, float, str, float]:
    """(threat_now, ttc_min, type of the min-ttc actor, ego speed) for the actors of one tick."""
    ego_a = next((a for a in actors if a.get("ego")), None)
    if ego_a is None:
        return False, math.inf, "", math.nan
    ego = _state(ego_a)
    threat, best, btype = False, math.inf, ""
    for a in actors:
        if a.get("ego"):
            continue
        o = _state(a)
        if FRONT_ONLY and not _in_front(ego, o):
            continue
        if not _may_reach(ego, o, onc_gt.TTC_HORIZON_S):
            continue
        thr = False
        if _may_reach(ego, o, HORIZON_S):
            thr, _ = onc_gt.threat_at(ego, o, HORIZON_S)
        ttc = onc_gt.ttc_geom(ego, o)
        threat = threat or thr
        if ttc < best:
            best, btype = ttc, str(a.get("base_type", a.get("type_id", "")))
    return threat, best, btype, float(ego_a.get("speed_mps", math.hypot(ego["vx"], ego["vy"])))


def build_gt(ticks: list) -> dict:
    """ticks: [{"t_s", "actors": [...]}] -> GT arrays (lists, json-able)."""
    t, thr, ttc, typ, v = [], [], [], [], []
    for tk in ticks:
        a, b, c, d = tick_gt(tk["actors"])
        t.append(float(tk["t_s"]))
        thr.append(bool(a))
        ttc.append(None if math.isinf(b) else float(b))
        typ.append(c)
        v.append(None if math.isnan(d) else d)
    return {"t_s": t, "threat": thr, "ttc_min": ttc, "type": typ, "v_ego": v}


def load_gt(cap: Path, ep: str, cache: Path | None = None) -> dict:
    cp = cache / f"{ep}.json" if cache is not None else None
    if cp is not None and cp.is_file():
        return json.loads(cp.read_text(encoding="utf-8"))
    with open(cap / "actors" / f"{ep}.jsonl", encoding="utf-8") as f:
        ticks = [json.loads(line) for line in f if line.strip()]
    gt = build_gt(ticks)
    if cp is not None:
        cp.parent.mkdir(parents=True, exist_ok=True)
        cp.write_text(json.dumps(gt), encoding="utf-8")
    return gt


# --------------------------------------------------------------------------- onsets
def rising_edges(level: np.ndarray) -> list[int]:
    lv = np.nan_to_num(np.asarray(level, float)) >= 1
    prev = np.concatenate([[False], lv[:-1]])
    return [int(i) for i in np.flatnonzero(lv & ~prev)]


def gt_arrays(gt: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = np.asarray(gt["t_s"], float)
    thr = np.asarray(gt["threat"], bool)
    ttc = np.array([math.inf if x is None else x for x in gt["ttc_min"]], float)
    return t, thr, ttc


def oracle_onsets(gt: dict) -> list[dict]:
    _, thr, _ = gt_arrays(gt)
    return [{"i": i, "vr": math.nan, "lat": math.nan, "cls": "gt"} for i in rising_edges(thr)]


def replay_onsets(tr: pd.DataFrame, gt: dict) -> list[dict]:
    """Onsets of a replay tracks.csv on the GT tick grid; each carries the radar columns / cls of its lead row."""
    t, _, _ = gt_arrays(gt)
    n = len(t)
    level = np.zeros(n)
    best: dict[int, tuple] = {}
    if n and len(tr) and "is_lead" in tr:
        lead = tr[pd.to_numeric(tr["is_lead"], errors="coerce").fillna(0) == 1]
        tm = t * 1000.0
        for _, r in lead.iterrows():
            vm = float(r["video_ms"])
            i = int(np.argmin(np.abs(tm - vm)))
            if abs(tm[i] - vm) > TICK_TOL_MS:
                continue
            lv = float(r["level"]) if pd.notna(r["level"]) else 0.0
            if i not in best or lv > best[i][0]:
                best[i] = (lv, r)
            level[i] = max(level[i], lv)
    out = []
    for i in rising_edges(level):
        r = best[i][1]

        def g(k):
            return float(r[k]) if k in r and pd.notna(r[k]) else math.nan

        out.append({"i": i, "vr": g("radar_vr_mps"), "lat": g("radar_lat_m"), "cls": str(r.get("cls", "none"))})
    return out


def gate_blocks(on: dict, v_ego: float, kind: str, m: float, hw: float) -> bool:
    lat, vr = on["lat"], on["vr"]
    if kind == "oncoming":
        if math.isnan(lat) or math.isnan(vr) or math.isnan(v_ego):
            return False
        return (-vr > v_ego + m) and (lat < -hw)
    if kind == "corridor":
        return (not math.isnan(lat)) and abs(lat) > hw
    raise ValueError(f"unknown gate {kind!r}")


# --------------------------------------------------------------------------- scoring
def score_episode(gt: dict, onsets: list[dict]) -> dict:
    """Per-episode result: false onsets, events (missed / unwarnable / lead time), duration."""
    t, thr, ttc = gt_arrays(gt)
    n = len(t)
    dt = float(np.median(np.diff(t))) if n > 1 else 0.1
    res = {"duration_s": (float(t[-1] - t[0]) + dt) if n else 0.0, "false": [], "events": [], "onsets": len(onsets)}
    for o in onsets:
        to = t[o["i"]]
        near = np.abs(t - to) <= ONSET_TOL_S + 1e-9
        if not np.any(thr & near):
            res["false"].append({"t_s": float(to), "type": o.get("cls", "none")})
    ot = np.array([t[o["i"]] for o in onsets], float)
    i = 0
    while i < n:
        if not thr[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and thr[j + 1]:
            j += 1
        t0 = t[i]
        ev = {"t_s": float(t0), "type": gt["type"][i], "unwarnable": bool(ttc[i] <= CRIT_TTC_S), "missed": False, "lead_ttc_s": None}
        if not ev["unwarnable"]:
            crit = np.flatnonzero(ttc[i:j + 1] <= CRIT_TTC_S)
            t_end = t[i + crit[0]] if len(crit) else t[j]
            inwin = [k for k, x in enumerate(ot) if t0 - EARLY_S - 1e-9 <= x <= t_end + 1e-9]
            if inwin:
                first = onsets[min(inwin, key=lambda k: ot[k])]["i"]
                ev["lead_ttc_s"] = None if math.isinf(ttc[first]) else float(ttc[first])
            else:
                ev["missed"] = True
        res["events"].append(ev)
        i = j + 1
    return res


def poisson_ci(k: int, hours: float, alpha: float = 0.05) -> tuple[float, float]:
    from scipy.stats import chi2
    if hours <= 0:
        return math.nan, math.nan
    lo = 0.0 if k == 0 else chi2.ppf(alpha / 2, 2 * k) / 2
    hi = chi2.ppf(1 - alpha / 2, 2 * k + 2) / 2
    return lo / hours, hi / hours


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    from scipy.stats import beta
    if n <= 0:
        return math.nan, math.nan
    lo = 0.0 if k == 0 else beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - alpha / 2, k + 1, n - k)
    return float(lo), float(hi)


def _num(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)


def aggregate(results: list[dict]) -> dict:
    hours = sum(r["duration_s"] for r in results) / 3600.0
    false = [f for r in results for f in r["false"]]
    events = [e for r in results for e in r["events"]]
    warnable = [e for e in events if not e["unwarnable"]]
    missed = [e for e in warnable if e["missed"]]
    lead = [e["lead_ttc_s"] for e in warnable if e["lead_ttc_s"] is not None]
    flo, fhi = poisson_ci(len(false), hours)
    mlo, mhi = clopper_pearson(len(missed), len(warnable))
    by_type: dict = {}
    for f in false:
        by_type.setdefault(f["type"] or "none", {"false": 0, "events": 0, "missed": 0})["false"] += 1
    for e in warnable:
        d = by_type.setdefault(e["type"] or "none", {"false": 0, "events": 0, "missed": 0})
        d["events"] += 1
        d["missed"] += int(e["missed"])
    return {"episodes": len(results), "exposure_h": hours, "onsets": sum(r["onsets"] for r in results),
            "false": len(false), "false_per_h": len(false) / hours if hours > 0 else None,
            "false_per_h_ci95": [_num(flo), _num(fhi)],
            "events": len(warnable), "unwarnable": len(events) - len(warnable), "missed": len(missed),
            "miss_rate": len(missed) / len(warnable) if warnable else None, "miss_ci95": [_num(mlo), _num(mhi)],
            "lead_time_median_s": float(np.median(lead)) if lead else None, "per_type": by_type}


def summarize(per_ep: dict[str, dict], scen: dict[str, str]) -> dict:
    out = aggregate(list(per_ep.values()))
    out["per_scenario"] = {s: aggregate([r for e, r in per_ep.items() if scen[e] == s]) for s in sorted(set(scen[e] for e in per_ep))}
    out["gate_subset"] = aggregate([r for e, r in per_ep.items() if scen[e] in GATE_SCENARIOS])
    return out


def apply_gate(onsets: list[dict], gt: dict, kind: str | None, m: float, hw: float) -> list[dict]:
    if kind is None:
        return onsets
    v = gt["v_ego"]
    return [o for o in onsets if not gate_blocks(o, math.nan if v[o["i"]] is None else v[o["i"]], kind, m, hw)]


def sweep_points(gate_sweep: bool) -> list[tuple[str, str | None, float, float]]:
    """[(point name, gate kind, m, hw)]."""
    pts: list = [("nogate", None, 0.0, 0.0)]
    if gate_sweep:
        pts += [(f"oncoming_m{m:g}_hw{hw:g}", "oncoming", m, hw) for m in GATE_M for hw in GATE_HW]
        pts += [(f"corridor_hw{hw:g}", "corridor", 0.0, hw) for hw in GATE_HW]
    return pts


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--cap", type=Path, required=True, help="capture folder")
    ap.add_argument("--config", choices=("camera", "camera_radar", "oracle"), required=True)
    ap.add_argument("--runs", type=Path, help="warn_rules_replay output folder (camera / camera_radar)")
    ap.add_argument("--point", default=None, help="point name for a non-sweep run (default nogate)")
    ap.add_argument("--gate-sweep", action="store_true", help="camera_radar: score the no-gate point and every radar gate point")
    ap.add_argument("--episodes", default=None, help="comma list; default: all of episodes.jsonl (oracle) / the runs found")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--gt-cache", type=Path, default=None)
    ap.add_argument("--front-only", action="store_true", help="amendment 53 post-hoc: GT threats only from actors ahead in the camera FOV")
    a = ap.parse_args(argv)
    global FRONT_ONLY
    FRONT_ONLY = bool(a.front_only)
    if a.gate_sweep and a.config != "camera_radar":
        ap.error("--gate-sweep needs --config camera_radar")
    eps_meta = {}
    with open(a.cap / "episodes.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                eps_meta[d["episode"]] = d
    runs: dict[str, Path] = {}
    if a.config != "oracle":
        if a.runs is None:
            ap.error("--runs is required for camera / camera_radar")
        for r in sorted(p for p in a.runs.iterdir() if (p / "tracks.csv").is_file()):
            runs[run_episode(r)] = r
        names = list(runs)
    else:
        names = list(eps_meta)
    if a.episodes:
        keep = {e.strip() for e in a.episodes.split(",") if e.strip()}
        names = [e for e in names if e in keep]
    names = [e for e in names if e in eps_meta]
    if not names:
        print("no episodes to score", file=sys.stderr)
        return 2
    points = sweep_points(a.gate_sweep) if a.config == "camera_radar" else [(a.point or "nogate", None, 0.0, 0.0)]
    gts = {e: load_gt(a.cap, e, a.gt_cache) for e in names}
    base = {e: (oracle_onsets(gts[e]) if a.config == "oracle" else replay_onsets(pd.read_csv(runs[e] / "tracks.csv"), gts[e])) for e in names}
    scen = {e: eps_meta[e]["scenario"] for e in names}
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for pname, kind, m, hw in points:
        per_ep = {e: score_episode(gts[e], apply_gate(base[e], gts[e], kind, m, hw)) for e in names}
        doc = {"config": a.config, "point": pname, "gate": kind, "m": m, "hw": hw, **summarize(per_ep, scen),
               "per_episode": {e: {"false": len(r["false"]), "events": len(r["events"]), "missed": sum(x["missed"] for x in r["events"]),
                                   "unwarnable": sum(x["unwarnable"] for x in r["events"]), "onsets": r["onsets"]}
                               for e, r in per_ep.items()}}
        p = a.out_dir / f"{a.config}__{pname}.json"
        p.write_text(json.dumps(doc, indent=1), encoding="utf-8")
        print(f"{a.config} {pname}: false={doc['false']} ({doc['false_per_h']}/h) events={doc['events']} missed={doc['missed']} "
              f"unwarnable={doc['unwarnable']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
