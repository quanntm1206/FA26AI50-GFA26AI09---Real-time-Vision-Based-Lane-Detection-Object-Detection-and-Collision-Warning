"""Python mirror of the app's lead=geo_hold path WITH lanes (app_fps_protocol_v1 amendment_54), for PC runs plus carla_lanes_clrnet.py lanes.

Mirror of apps/android/app/src/proto/java/com/fa26ai71/adas/proto/ with the default run config (lead_ext = off, lead_hold_recheck = off,
onset debounce off: leadExt = holdExt = null, AdasPipeline.kt:690-691):
  AdasPipeline.kt:692-694   ego = LeadSelector.egoLaneFromUfld(decisionLanes, W, H, minPoints 2); lane_source = last: the lane result of the frame
                            (metrics.csv lane_seq -> lanes.csv seq); no result / no lanes -> ego = null.
  AdasPipeline.kt:695-697   geo = GeoCorridor(cx, cy, camH) for lead != app.
  AdasPipeline.kt:712       selected = LeadSelector.select(tracks, ego, W, H, yHorizonFrac, geo = geo, ext = null).
  AdasPipeline.kt:713-717   geo_hold and ego == null: LeadHold.update(selected, tracks, tNs, ego, relationOf = "ADJACENT" when
                            |lateralM| > 1.5 * halfWidthM) (= scripts/phone/geo_hold_replay.py).
  AdasPipeline.kt:718-719   otherwise (an ego pair exists): LeadHold.update(selected, tracks, tNs, ego) with the default relationOf = null.
  LeadSelector.kt:13-21     GeoCorridor (halfWidthM 1.75, lateralM = (bottomCenterX - cx) * camH / (bottomY - horizonY), null for dy <= 1).
  LeadSelector.kt:53-91     select (:69-87 inEgoPolygon, :89-91 pool): candidates = VEHICLE classes with rangeM != null; inLane = candidates in the ego polygon
                            (needs >= 2 points per boundary, x of both boundaries at the box bottom row by interpX, lo <= x <= hi);
                            pool = inLane when not empty else the candidates inside the GeoCorridor; the pool's minimum range.
  LeadSelector.kt:94-116    egoLaneFromUfld (lanes with >= 2 points, x at 0.9 H, nearest boundary left (x <= W/2) and right (x >= W/2)) and
  LeadSelector.kt:118-130   interpX = scripts/phone/lead_ext_replay.py ego_lane / interp_x.
  LeadHold.kt:62-66         held track missing -> release; :72-77 age > 2.0 s -> release; :79-83 relation ADJACENT -> release (geo path only);
  LeadHold.kt:85-99         lateral jump needs metre lateral (lateralMOf = null here) so only the image-space test runs: with an ego pair
                            and no metre lateral the held track must stay inside the ego polygon widened by 0.5 lane width
                            (insideWidenedEgoLane, LeadHold.kt:128-150, pad = 0.5 * laneW * 0.5 each side), else release;
  LeadHold.kt:101-110       range jump > 0.3 of the remembered range -> release; the remembered range follows the held track.
Frames are the distinct video_ms of tracks.csv in order; t_ns = video_ms * 1e6.

  python scripts/phone/geo_hold_lanes_replay.py --runs E:/week_runs/a53v2b/cam_in --lanes E:/week_runs/a54/lanes --out DIR
      --w 1280 --h 720 --cx 640 --cy 326.5 --cam-h 1.5
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geo_hold_replay as G  # noqa: E402
import lead_ext_replay as L  # noqa: E402

SRC_EGO, SRC_GEO, SRC_GEO_NOEGO, SRC_HELD_EGO, SRC_HELD_GEO = "ego_polygon", "geo_with_ego", "geo_no_ego", "held_ego", "held_geo"


def in_ego(t, ego) -> bool:
    """LeadSelector.select.inEgoPolygon (ext = null)."""
    if ego is None or len(ego[0]) < 2 or len(ego[1]) < 2:
        return False
    x, y = (t["x1"] + t["x2"]) / 2, t["y2"]
    xl, xr = L.interp_x(ego[0], y), L.interp_x(ego[1], y)
    if xl is None or xr is None:
        return False
    return min(xl, xr) <= x <= max(xl, xr)


def select(tracks, ego, geo):
    """LeadSelector.select with a GeoCorridor. Returns (track | None, source of the pool)."""
    cands = [t for t in tracks if t["cls"] in G.VEHICLE and t["range"] is not None]
    if not cands:
        return None, None
    lane = [t for t in cands if in_ego(t, ego)]
    if lane:
        return min(lane, key=lambda t: t["range"]), SRC_EGO
    pool = [t for t in cands if geo.contains(t)]
    return (min(pool, key=lambda t: t["range"]), SRC_GEO) if pool else (None, None)


class LeadHold:
    """LeadHold.update with lateralMOf = null, staleOf = false, ext = null; relation_of only on the geo_hold ego == null path."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.tid = self.t_ns = self.rng = None  # LeadHold.kt:32-37

    def update(self, selected, tracks, t_ns, ego, relation_of=None):
        """(lead | None, held: bool)."""
        if selected is not None:  # :50-53
            self.tid, self.t_ns, self.rng = selected["id"], t_ns, selected["range"]
            return selected, False
        if self.tid is None or self.t_ns is None:  # :57-60
            return None, False
        held = next((t for t in tracks if t["id"] == self.tid), None)
        if held is None:  # :62-66
            self.reset()
            return None, False
        if (t_ns - self.t_ns) / 1e9 > G.HOLD_S:  # :79-83
            self.reset()
            return None, False
        rel = relation_of(held) if relation_of else None  # :79-83
        if rel is not None and rel == "ADJACENT":
            self.reset()
            return None, False
        if ego is not None and not L.LeadHold._inside_widened(held, ego):  # :92-99 image-space test (curLat == rememberedLat == null)
            self.reset()
            return None, False
        cur = held["range"]  # :101-110
        if cur is not None and self.rng is not None and abs(self.rng) > 0.0 and abs(cur - self.rng) / abs(self.rng) > G.RANGE_JUMP:
            self.reset()
            return None, False
        if cur is not None:
            self.rng = cur
        return held, True


def step(hold, tracks, ego, t_ns, geo):
    """One frame of AdasPipeline.kt:712-720. Returns (lead | None, source | None)."""
    sel, src = select(tracks, ego, geo)
    if ego is None:
        lead, held = hold.update(sel, tracks, t_ns, None, relation_of=lambda t: (
            "ADJACENT" if (lat := geo.lateral_m(t)) is not None and abs(lat) > G.RELEASE_LATERAL_FACTOR * geo.half_width_m else None))
    else:
        lead, held = hold.update(sel, tracks, t_ns, ego)
    if lead is None:
        return None, None
    if held:
        return lead, SRC_HELD_GEO if ego is None else SRC_HELD_EGO
    return lead, src if ego is not None else SRC_GEO_NOEGO


def load_lanes(lanes_dir: Path | None, ep: str, by_video_ms: bool = False):
    """(lane results by seq, lane_seq by t_ns) of <lanes_dir>/<ep>; empty dicts when the episode has no lanes.

    by_video_ms (A73 phone-run layout, --a73-layout): metrics.csv t_ns is the phone clock, so lane_seq is keyed by the frame's
    video_ms * 1e6 (the same t_ns replay_rows derives from tracks.csv video_ms)."""
    if lanes_dir is None:
        return {}, {}
    d = lanes_dir / ep
    if not (d / "lanes.csv").exists() or not (d / "metrics.csv").exists():
        return {}, {}
    res = {}
    for r in csv.DictReader(open(d / "lanes.csv", newline="", encoding="utf-8")):
        res[int(r["seq"])] = (L._parse(r["lanes"]), int(r["img_w"]), int(r["img_h"]))
    seq_of = {}
    for r in csv.DictReader(open(d / "metrics.csv", newline="", encoding="utf-8")):
        if r.get("lane_seq"):
            key = int(round(float(r["video_ms"]) * 1e6)) if by_video_ms else int(r["t_ns"])
            seq_of[key] = int(r["lane_seq"])
    return res, seq_of


def replay_rows(rows, geo, w, h, lanes=None, seq_of=None):
    """({row index: "1" | "0"}, per-frame sources) for tracks.csv rows (DictReader dicts); frames = distinct video_ms in order."""
    lanes, seq_of = lanes or {}, seq_of or {}
    order, frames = [], {}
    for i, r in enumerate(rows):
        k = r["video_ms"]
        if k not in frames:
            frames[k] = []
            order.append(k)
        frames[k].append(i)
    hold = LeadHold()
    lead_of, sources = {}, []
    for k in order:
        tracks = [{"id": int(rows[i]["track_id"]), "cls": rows[i]["cls"], "x1": float(rows[i]["x1"]), "y1": float(rows[i]["y1"]),
                   "x2": float(rows[i]["x2"]), "y2": float(rows[i]["y2"]), "range": G._f(rows[i].get("range_m"))} for i in frames[k]]
        t_ns = int(round(float(k) * 1e6))
        res = lanes.get(seq_of.get(t_ns))
        ego = L.ego_lane(res[0], res[1], res[2]) if res else None
        lead, src = step(hold, tracks, ego, t_ns, geo)
        lead_of[k] = lead["id"] if lead else None
        sources.append(src)
    flags = {}
    for k in order:
        lid, marked = lead_of[k], False
        for i in frames[k]:
            hit = lid is not None and not marked and int(rows[i]["track_id"]) == lid
            marked = marked or hit
            flags[i] = "1" if hit else "0"
    return flags, sources


def ep_of_run(run_name: str, episodes: list[str]) -> str | None:
    """Run T_<safe> -> episode, safe = re.sub(r"[^0-9A-Za-z]", "x", episode)."""
    for ep in episodes:
        if run_name == "T_" + re.sub(r"[^0-9A-Za-z]", "x", ep):
            return ep
    return None


def process_run(run: Path, out: Path, geo, w, h, lanes_dir: Path | None, ep: str | None, a73_layout: bool = False):
    out.mkdir(parents=True, exist_ok=True)
    for f in run.iterdir():
        if f.is_file() and f.name != "tracks.csv":
            shutil.copyfile(f, out / f.name)
    raw = (run / "tracks.csv").read_bytes().decode("utf-8")
    eol = "\r\n" if "\r\n" in raw else "\n"
    with open(run / "tracks.csv", newline="", encoding="utf-8") as fi:
        rd = csv.DictReader(fi)
        fields = rd.fieldnames
        rows = list(rd)
    lanes, seq_of = load_lanes(lanes_dir, ep, a73_layout) if ep else ({}, {})
    flags, sources = replay_rows(rows, geo, w, h, lanes, seq_of)
    for i, r in enumerate(rows):
        r["is_lead"] = flags[i]
    with open(out / "tracks.csv", "w", newline="", encoding="utf-8") as fo:
        wr = csv.DictWriter(fo, fieldnames=fields, lineterminator=eol)
        wr.writeheader()
        wr.writerows(rows)
    cnt = {s: sources.count(s) for s in (SRC_EGO, SRC_GEO, SRC_GEO_NOEGO, SRC_HELD_EGO, SRC_HELD_GEO)}
    n_lead = sum(v is not None for v in sources)
    return {"episode": ep, "has_lanes": bool(lanes), "frames": len(sources), "lead_frames": n_lead,
            "lead_from_ego_polygon": cnt[SRC_EGO], "lead_from_geo_fallback_ego_present": cnt[SRC_GEO],
            "lead_from_geo_no_ego": cnt[SRC_GEO_NOEGO], "held_with_ego": cnt[SRC_HELD_EGO], "held_geo_no_ego": cnt[SRC_HELD_GEO]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", required=True)
    ap.add_argument("--lanes", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--w", type=int, default=1280)
    ap.add_argument("--h", type=int, default=720)
    ap.add_argument("--cx", type=float, default=640.0)
    ap.add_argument("--cy", type=float, default=326.5)
    ap.add_argument("--cam-h", type=float, default=1.5)
    ap.add_argument("--a73-layout", action="store_true",
                    help="A73 phone-run layout: --lanes holds <run folder name>/{lanes.csv, metrics.csv} (episode = run name) and the frame -> lane "
                         "result link is metrics.csv video_ms (its t_ns is the phone clock). Default (CARLA) behaviour is unchanged.")
    ap.add_argument("--episodes", default=None, help="file with one episode per line (default: the sub-folders of --lanes)")
    a = ap.parse_args(argv)
    geo = G.GeoCorridor(a.cx, a.cy, a.cam_h)
    root, out = Path(a.runs), Path(a.out)
    lanes_dir = Path(a.lanes) if a.lanes else None
    if a.a73_layout:
        eps = sorted(p.name for p in lanes_dir.iterdir() if p.is_dir()) if lanes_dir and lanes_dir.exists() else []
    elif a.episodes:
        eps = [ln.strip() for ln in Path(a.episodes).read_text(encoding="utf-8").splitlines() if ln.strip()]
    else:
        eps = sorted(p.name for p in lanes_dir.iterdir() if p.is_dir()) if lanes_dir and lanes_dir.exists() else []
    summ = {"amendment": "amendment_54", "runs": {}}
    for run in G.find_runs(root):
        ep = run.name if (a.a73_layout and run.name in eps) else ep_of_run(run.name, eps)
        st = process_run(run, out if run == root else out / run.name, geo, a.w, a.h, lanes_dir, ep, a.a73_layout)
        st["lead_frames_lane_ego"] = st["lead_from_ego_polygon"]
        st["lead_frames_geo_fallback"] = st["lead_frames"] - st["lead_from_ego_polygon"]
        summ["runs"][run.name] = st
        print(json.dumps({"run": run.name, **st}), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "lead_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
