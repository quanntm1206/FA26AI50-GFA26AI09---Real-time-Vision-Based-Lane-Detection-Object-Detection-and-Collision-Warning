"""Event-level crossing F1 on the one-shot CARLA maps (model FT1r4), from the stored frame labels + predictions (read-only).

Event = maximal run of 'crossed' frames in one episode; runs separated by <= GAP frames (0.5 s at 10 Hz) are merged.
'unknown' frames are neutral (neither extend nor break a run on their own). A predicted event matches a GT event
when they overlap after widening the GT event by TOL frames on each side (one-to-one, greedy by time).
TP = matched GT events, FN = unmatched GT events, FP = unmatched predicted events. Onset delay = pred start - GT start.
CI95: bootstrap over episodes (2,000 resamples, seed 17), same unit as <map>_ci_v1.json. Writes carla_event_f1.json.
"""
import json
from pathlib import Path

import numpy as np

B = "E:/FA26AI71_Quan/artifacts/lane/intrusion_next/"
MAPS = {"Town12": "dm_town12_oneshot_20261003/{m}", "Town11": "dp_town11_oneshot_20261003/{m}",
        "Town13": "ds_town13_oneshot_20261003/{m}", "Town13x": "du_town13x_oneshot_20261003/{m}"}
GAP, TOL, FPS = 5, 5, 10.0


def runs(seq):
    """seq: list of 'crossed'/'not_crossed'/'unknown' -> [(start, end_inclusive)] of crossed runs, gaps <= GAP merged."""
    idx = [i for i, s in enumerate(seq) if s == "crossed"]
    out = []
    for i in idx:
        if out and i - out[-1][1] - 1 <= GAP and all(seq[j] != "not_crossed" or i - out[-1][1] - 1 <= GAP
                                                      for j in range(out[-1][1] + 1, i)):
            out[-1][1] = i
        else:
            out.append([i, i])
    return [tuple(r) for r in out]


def match(gt, pr):
    used, tp, delays = set(), 0, []
    for gs, ge in gt:
        for k, (ps, pe) in enumerate(pr):
            if k not in used and ps <= ge + TOL and pe >= gs - TOL:
                used.add(k)
                tp += 1
                delays.append(ps - gs)
                break
    return tp, len(gt) - tp, len(pr) - len(used), delays


def f1(tp, fn, fp):
    return 2 * tp / (2 * tp + fn + fp) if tp + fn + fp else float("nan")


res = {}
for name, pat in MAPS.items():
    m = name.lower()
    lab = json.load(open(B + pat.format(m=f"labels_{m}_eval.json"), encoding="utf-8-sig"))
    pred = json.load(open(B + pat.format(m=f"{m}_metrics_FT1r4_v1.json"), encoding="utf-8-sig"))["predictions"]
    eps = []
    for e in lab["episodes"]:
        g = [f["label"] for f in e["frames"]]
        p = [pred.get(f"{e['episode_id']}#{f['index']}", {}).get("label", "unknown") for f in e["frames"]]
        tp, fn, fp, d = match(runs(g), runs(p))
        eps.append({"episode": e["episode_id"], "maneuver": e["maneuver"], "side": e["side"], "tp": tp, "fn": fn, "fp": fp, "delays": d})
    tot = {k: sum(x[k] for x in eps) for k in ("tp", "fn", "fp")}
    rng = np.random.default_rng(17)
    bs = []
    for _ in range(2000):
        s = [eps[i] for i in rng.integers(0, len(eps), len(eps))]
        bs.append(f1(*(sum(x[k] for x in s) for k in ("tp", "fn", "fp"))))
    delays = [d for x in eps for d in x["delays"]]
    res[name] = {**tot, "n_episodes": len(eps), "n_gt_events": tot["tp"] + tot["fn"],
                 "event_f1": f1(tot["tp"], tot["fn"], tot["fp"]),
                 "ci95_event_f1": [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))],
                 "fp_by_maneuver": {mv: sum(x["fp"] for x in eps if x["maneuver"] == mv) for mv in sorted({x["maneuver"] for x in eps})},
                 "onset_delay_s": {"median": float(np.median(delays)) / FPS if delays else None,
                                   "p90": float(np.percentile(delays, 90)) / FPS if delays else None},
                 "episodes": eps}
json.dump({"gap_frames": GAP, "tol_frames": TOL, "fps": FPS, "maps": res},
          open(Path(__file__).with_suffix(".json"), "w", encoding="utf-8"), indent=1)
for k, v in res.items():
    print(k, {x: (round(y, 3) if isinstance(y, float) else y) for x, y in v.items() if x not in ("episodes", "ci95_event_f1")},
          [round(c, 3) for c in v["ci95_event_f1"]])
