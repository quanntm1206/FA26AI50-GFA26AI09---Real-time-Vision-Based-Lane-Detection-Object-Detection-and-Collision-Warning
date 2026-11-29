"""amendment 30: score phone runs of the CARLA replay clips (carla_replay_prepare.py) against the capture GT.

GT per frame (<capture>/frames.jsonl, 10 Hz): gap = gt_gap_m (lead rear bumper minus ego front bumper), closing = gt_speed_mps -
lead_speed_mps; GT TTC = gap / closing when closing > 0.5 m/s, else none. In-path vehicle: FCW captures always have one (the scenario
lead); FA captures have one only when the frame record has a non-null inpath_actor_id.
Phone: the lead row (is_lead == 1) of tracks.csv, frame = rint(video_ms * 10 / 1000); warned = its level >= 1.

Metrics (definitions of carla_fa_protocol_v1 / fa_heldout_v1 and the FCW v1 "warned at GT TTC >= 2 s"):
  per FCW episode (scenario not FOLLOW / CUTIN / ADJPASS): timely = the first warned frame has GT TTC >= 2.0 s; warned_any; missed =
    no warned frame while GT TTC <= 2.7 s;
  false onsets: rising edges of warned where GT TTC >= 3 s or there is no in-path vehicle (any capture), per minute of clip;
  frame-level FCW: positive = GT TTC <= 2.7 s; precision / recall over frames.
Run folders are matched to clips by the clip name in headless.json (video). Output JSON per variant (run_config lead tag) and total.

  python scripts/phone/carla_replay_score.py --runs <dir of run folders> --manifest E:/adastest_data/carla_replay/kitti_replay_manifest.json \
      --captures E:/FA26AI71_Quan/carla_captures --out carla_score.json
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd

FA_SCENARIOS = {"FOLLOW", "CUTIN", "ADJPASS"}


def load_gt(captures: Path) -> dict:
    gt: dict = {}
    for cap in sorted(p for p in captures.iterdir() if (p / "frames.jsonl").is_file()):
        fa = cap.name.startswith("capture_fa")
        with open(cap / "frames.jsonl", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                k = (cap.name, r["episode"])
                d = gt.setdefault(k, {"scenario": r.get("scenario", ""), "ttc": {}, "inpath": {}})
                i = int(round(float(r["t_s"]) * 10))
                gap, ego, lead = r.get("gt_gap_m"), r.get("gt_speed_mps"), r.get("lead_speed_mps")
                closing = (ego - lead) if (ego is not None and lead is not None) else None
                d["ttc"][i] = gap / closing if (gap is not None and closing is not None and closing > 0.5 and gap > 0) else None
                d["inpath"][i] = (r.get("inpath_actor_id") is not None) if fa else (gap is not None)
    return gt


def score_run(tr: pd.DataFrame, g: dict) -> dict:
    lead = tr[tr.is_lead == 1].assign(f=(tr.video_ms * 10 / 1000).round().astype(int))
    warned_frames = set(lead[lead.level >= 1].f.tolist())
    frames = sorted(g["ttc"])
    tp = fp = fn = 0
    onsets = 0
    prev = False
    first_warn_ttc = None
    for i in frames:
        w = i in warned_frames
        ttc = g["ttc"].get(i)
        pos = ttc is not None and ttc <= 2.7
        tp += w and pos
        fp += w and not pos
        fn += (not w) and pos
        # false onset: rising edge while there is no GT TTC < 3 s (no in-path vehicle, not closing = infinite TTC, or TTC >= 3 s)
        if w and not prev and not (ttc is not None and ttc < 3.0):
            onsets += 1
        if w and first_warn_ttc is None:
            first_warn_ttc = ttc
        prev = w
    has_pos = any(t is not None and t <= 2.7 for t in g["ttc"].values())
    return {"frames": len(frames), "minutes": len(frames) / 600.0, "tp": tp, "fp": fp, "fn": fn, "false_onsets": onsets,
            "fcw_episode": g["scenario"] not in FA_SCENARIOS and has_pos,
            "timely": first_warn_ttc is not None and first_warn_ttc >= 2.0,
            "warned_any": bool(warned_frames & set(frames)),
            "missed": has_pos and not any((i in warned_frames) for i in frames if g["ttc"].get(i) is not None and g["ttc"][i] <= 2.7)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--captures", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    man = {c["file"]: c for c in json.loads(a.manifest.read_text(encoding="utf-8"))["clips"]}
    gt = load_gt(a.captures)
    by_var: dict = defaultdict(list)
    for run in sorted(p for p in a.runs.iterdir() if (p / "tracks.csv").is_file() and "attempt" not in p.name):
        clip = json.loads((run / "headless.json").read_text(encoding="utf-8")).get("video", "")
        c = man.get(Path(clip).name)
        if c is None:
            continue
        rj = json.loads((run / "run.json").read_text(encoding="utf-8"))
        var = rj.get("settings", {}).get("run_config", {}).get("lead", "app")
        r = score_run(pd.read_csv(run / "tracks.csv"), gt[(c["capture"], c["episode"])])
        by_var[var].append({"run": run.name, "capture": c["capture"], "episode": c["episode"], **r})
    out = {}
    for var, rows in by_var.items():
        df = pd.DataFrame(rows)
        tot = {}
        for cap, g in df.groupby("capture"):
            fcw = g[g.fcw_episode]
            tot[cap] = {"episodes": len(g), "minutes": float(g.minutes.sum()),
                        "false_onsets": int(g.false_onsets.sum()), "false_per_min": float(g.false_onsets.sum() / g.minutes.sum()),
                        "precision": float(g.tp.sum() / max(g.tp.sum() + g.fp.sum(), 1)),
                        "recall": float(g.tp.sum() / max(g.tp.sum() + g.fn.sum(), 1)),
                        "fcw_episodes": int(len(fcw)), "timely": int(fcw.timely.sum()), "missed": int(fcw.missed.sum())}
        out[var] = {"by_capture": tot, "episodes": rows}
    a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    for var, v in out.items():
        print(var, json.dumps(v["by_capture"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
