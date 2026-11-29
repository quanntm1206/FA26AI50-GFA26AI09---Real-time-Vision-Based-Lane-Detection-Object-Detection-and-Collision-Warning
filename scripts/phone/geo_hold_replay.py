"""Python mirror of the app's lead=geo_hold path (amendment 42b) for PC tracks without lanes.

Mirror of AdasPipeline (apps/android/app/src/proto/java/com/fa26ai71/adas/proto/):
  AdasPipeline.kt:323-324   setLeadGeo: GeoCorridor(cx, cy, camH); cx / cy default to W/2 and y_horizon_frac * H (here passed by --cx/--cy).
  AdasPipeline.kt:694-702   geo_hold branch (ego == null): LeadHold.update with relationOf = "ADJACENT" when |lateralM| > 1.5 * halfWidthM.
  LeadSelector.kt:12-22     GeoCorridor (halfWidthM 1.75, lateralM, contains).
  LeadSelector.kt:50-90     LeadSelector.select (VEHICLE classes, rangeM != null, geo pool, min range).
  LeadHold.kt:35-117        LeadHold.update (hold 2.0 s, relation release, range jump 0.3).
Defaults: with the default run config leadExtMode = off and lead_hold_recheck = off (AdasPipeline.kt:382-394), so leadExt = null and
holdExt = null; ego = None on every frame (no lane model), so the widened-ego-lane test of LeadHold never runs.

  python scripts/phone/geo_hold_replay.py --runs DIR --out DIR --w 1164 --h 874 --cx 582 --cy 437 --cam-h 1.22
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

# LeadSelector.kt:30-32
VEHICLE = {"car", "truck", "bus", "motorcycle", "bicycle", "rider", "pedestrian"}
HALF_WIDTH_M = 1.75  # LeadSelector.kt:12 GeoCorridor.halfWidthM
RELEASE_LATERAL_FACTOR = 1.5  # AdasPipeline.kt:697-699
HOLD_S = 2.0  # LeadHold.kt:23 holdS
RANGE_JUMP = 0.3  # LeadHold.kt:26 maxRangeJumpFrac


class GeoCorridor:
    """LeadSelector.kt:12-22."""

    def __init__(self, cx, horizon_y, cam_h, half_width_m=HALF_WIDTH_M):
        self.cx, self.horizon_y, self.cam_h, self.half_width_m = cx, horizon_y, cam_h, half_width_m

    def lateral_m(self, t):
        """LeadSelector.kt:14-18: (bottomCenterX - cx) * camH / (bottomY - horizonY); None when dy <= 1."""
        dy = t["y2"] - self.horizon_y
        if dy <= 1.0:
            return None
        return ((t["x1"] + t["x2"]) / 2 - self.cx) * self.cam_h / dy

    def contains(self, t):
        """LeadSelector.kt:20."""
        lat = self.lateral_m(t)
        return abs(lat) <= self.half_width_m if lat is not None else False


def select(tracks, geo):
    """LeadSelector.select with ego = None, ext = None (LeadSelector.kt:68-90)."""
    cands = [t for t in tracks if t["cls"] in VEHICLE and t["range"] is not None]
    pool = [t for t in cands if geo.contains(t)]
    return min(pool, key=lambda t: t["range"]) if pool else None


class LeadHold:
    """LeadHold.kt update() with ego = None, ext = None, lateralMOf = null, staleOf = false."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.tid = self.t_ns = self.rng = None  # LeadHold.kt:33-40

    def update(self, selected, tracks, t_ns, relation_of):
        if selected is not None:  # LeadHold.kt:54-57
            self.tid, self.t_ns, self.rng = selected["id"], t_ns, selected["range"]
            return selected
        if self.tid is None or self.t_ns is None:  # LeadHold.kt:62-64
            return None
        held = next((t for t in tracks if t["id"] == self.tid), None)
        if held is None:  # :67-71
            self.reset()
            return None
        if (t_ns - self.t_ns) / 1e9 > HOLD_S:  # :79-83
            self.reset()
            return None
        rel = relation_of(held)  # :85-90
        if rel is not None and rel == "ADJACENT":
            self.reset()
            return None
        # LeadHold.kt:92-108: lateral-jump checks need metre lateral / ego lane; both absent here.
        cur = held["range"]  # :110-117
        if cur is not None and self.rng is not None and abs(self.rng) > 0.0 and abs(cur - self.rng) / abs(self.rng) > RANGE_JUMP:
            self.reset()
            return None
        if cur is not None:  # updateRememberedGeometry
            self.rng = cur
        return held


def _f(v):
    return float(v) if v not in ("", None) else None


def replay_rows(rows, geo):
    """Per-frame lead track_id (None = no lead), frames grouped by video_ms in order of appearance."""
    order, frames = [], {}
    for i, r in enumerate(rows):
        k = r["video_ms"]
        if k not in frames:
            frames[k] = []
            order.append(k)
        frames[k].append(i)
    hold = LeadHold()
    lead_of = {}
    for k in order:
        tracks = [{"id": int(rows[i]["track_id"]), "cls": rows[i]["cls"], "conf": _f(rows[i].get("conf")),
                   "x1": float(rows[i]["x1"]), "y1": float(rows[i]["y1"]), "x2": float(rows[i]["x2"]), "y2": float(rows[i]["y2"]),
                   "range": _f(rows[i].get("range_m"))} for i in frames[k]]
        t_ns = int(round(float(k) * 1e6))
        sel = select(tracks, geo)
        lead = hold.update(sel, tracks, t_ns, lambda t: (
            "ADJACENT" if (lat := geo.lateral_m(t)) is not None and abs(lat) > RELEASE_LATERAL_FACTOR * geo.half_width_m else None))
        lead_of[k] = lead["id"] if lead else None
    new = []
    for k in order:
        lid, marked = lead_of[k], False
        for i in frames[k]:
            hit = lid is not None and not marked and int(rows[i]["track_id"]) == lid
            marked = marked or hit
            new.append((i, "1" if hit else "0"))
    return dict(new)


def process_run(run: Path, out: Path, geo):
    out.mkdir(parents=True, exist_ok=True)
    for f in run.iterdir():
        if f.is_file() and f.name not in ("tracks.csv", "run.json"):
            shutil.copyfile(f, out / f.name)
    raw = (run / "tracks.csv").read_bytes().decode("utf-8")
    eol = "\r\n" if "\r\n" in raw else "\n"
    with open(run / "tracks.csv", newline="", encoding="utf-8") as fi:
        rd = csv.DictReader(fi)
        fields = rd.fieldnames
        rows = list(rd)
    flags = replay_rows(rows, geo)
    for i, r in enumerate(rows):
        r["is_lead"] = flags[i]
    with open(out / "tracks.csv", "w", newline="", encoding="utf-8") as fo:
        wr = csv.DictWriter(fo, fieldnames=fields, lineterminator=eol)
        wr.writeheader()
        wr.writerows(rows)
    rj = json.loads((run / "run.json").read_text(encoding="utf-8"))
    rj.setdefault("run_config", {})["lead"] = "geo_hold_replay"
    (out / "run.json").write_text(json.dumps(rj, indent=1, ensure_ascii=False), encoding="utf-8")
    return len(rows), sum(v == "1" for v in flags.values())


def find_runs(root: Path):
    if (root / "tracks.csv").exists():
        return [root]
    return sorted(p for p in root.iterdir() if p.is_dir() and (p / "tracks.csv").exists())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--w", type=int, required=True)
    ap.add_argument("--h", type=int, required=True)
    ap.add_argument("--cx", type=float, default=None)
    ap.add_argument("--cy", type=float, default=None)
    ap.add_argument("--cam-h", type=float, required=True)
    a = ap.parse_args(argv)
    geo = GeoCorridor(a.cx if a.cx is not None else a.w / 2.0, a.cy if a.cy is not None else 0.45 * a.h, a.cam_h)
    root, out = Path(a.runs), Path(a.out)
    for run in find_runs(root):
        dst = out if run == root else out / run.name
        n, k = process_run(run, dst, geo)
        print(json.dumps({"run": run.name, "rows": n, "lead_rows": k}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
