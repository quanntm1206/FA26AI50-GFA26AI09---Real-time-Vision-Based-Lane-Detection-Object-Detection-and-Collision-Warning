"""Where do the phone's KITTI false FCW warnings come from? (analysis after amendment 15; read-only, no gate).

Same matcher, GT and false-warning definition as scripts/phone/kitti_replay_score.py (metrics(): a false warning = a rising edge of the
lead's level >= 1, per lead track, at a frame where its matched GT is not positive; GT positive = matched GT in the corridor |X| <= 1.75 m
with GT TTC of the near face in (0, 2.7] s). Every false onset is put in ONE cause, first match wins:
  no_gt          lead box matches no GT object (detector false positive, or an object KITTI did not label / DontCare)
  out_corridor   matched GT with |X| > 1.75 m (the phone's GeoCorridor picked an object outside the ego corridor)
  gt_not_closing matched GT in the corridor, GT TTC missing or <= 0 (object not approaching: same speed, receding, stationary ego)
  ttc_near_thr   in the corridor and closing, GT TTC in (2.7, 4.0] s (phone TTC under-estimate near the threshold)
  ttc_far        in the corridor and closing, GT TTC > 4.0 s (large TTC error)
Per onset also: sequence, frame, track, class, phone range / TTC, GT z / TTC / X, and how many frames the warning lasted.

  DTT_ROOT="E:/Đồ án" python scripts/phone/kitti_false_warnings.py --runs <run folders> --dtt D:/FA26AI71_pipe/Distance_TTC_v2 --out fw.json
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kitti_replay_score as KS  # noqa: E402

NEAR_THR_S = 4.0
CAUSES = ("no_gt", "out_corridor", "gt_not_closing", "ttc_near_thr", "ttc_far")


def cause_of(r) -> str:
    if not np.isfinite(r.gt_track):
        return "no_gt"
    if not (abs(r.X) <= KS.HALF_W):
        return "out_corridor"
    if not (np.isfinite(r.ttc_near) and r.ttc_near > 0):
        return "gt_not_closing"
    return "ttc_near_thr" if r.ttc_near <= NEAR_THR_S else "ttc_far"


def false_onsets(rows, warn: float) -> list[dict]:
    lead = rows[rows.is_lead == 1]
    gt_pos = (rows.ttc_near > 0) & (rows.ttc_near <= warn) & (rows.X.abs() <= KS.HALF_W)
    out = []
    for _, g in lead.sort_values("frame").groupby("track_id"):
        lv = g.level.to_numpy()
        if not len(lv):
            continue
        on = np.r_[lv[0] >= 1, (lv[1:] >= 1) & (lv[:-1] < 1)]
        pos = gt_pos.loc[g.index].to_numpy()
        for k in np.flatnonzero(on & ~pos):
            r = g.iloc[k]
            dur = 0
            while k + dur < len(lv) and lv[k + dur] >= 1:
                dur += 1
            out.append({"frame": int(r.frame), "track": str(r.track_id), "cls": r.cls, "cause": cause_of(r),
                        "range_m": float(r.range_m) if np.isfinite(r.range_m) else None,
                        "ttc_s": float(r.ttc_s) if np.isfinite(r.ttc_s) else None,
                        "gt_type": r.gt_type, "gt_z": float(r.z_near) if np.isfinite(r.z_near) else None,
                        "gt_ttc": float(r.ttc_near) if np.isfinite(r.ttc_near) else None,
                        "gt_X": float(r.X) if np.isfinite(r.X) else None, "frames_warned": int(dur)})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--dtt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    tio, label_refs, greedy_match = KS.load_dtt(a.dtt)
    cfg = tio.load_config()
    t = cfg["ttc"]
    per_seq, minutes = {}, 0.0
    for run in sorted(p for p in a.runs.iterdir() if (p / "tracks.csv").is_file()):
        r = KS.read_run(run)
        gt = KS.gt_sequence(tio, label_refs, cfg, r["seq"])
        minutes += (gt.frame.max() + 1) / t["fps"] / 60.0
        rows = KS.match_run(gt, r["tracks"], greedy_match, cfg["yolo"]["match_iou"], t["fps"])
        per_seq[r["seq"]] = false_onsets(rows, t["warn_s"])
    allf = [dict(o, seq=s) for s, v in per_seq.items() for o in v]
    by = collections.Counter(o["cause"] for o in allf)
    summary = {"false_onsets": len(allf), "minutes": round(minutes, 2), "per_min": round(len(allf) / minutes, 3) if minutes else None,
               "by_cause": {c: by.get(c, 0) for c in CAUSES},
               "by_cause_per_min": {c: round(by.get(c, 0) / minutes, 3) for c in CAUSES},
               "one_frame_warnings": sum(1 for o in allf if o["frames_warned"] <= 1),
               "by_seq": {s: len(v) for s, v in per_seq.items()},
               "by_class": dict(collections.Counter(o["cls"] for o in allf))}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"summary": summary, "onsets": allf}, indent=1, default=lambda o: None), encoding="utf-8")
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
