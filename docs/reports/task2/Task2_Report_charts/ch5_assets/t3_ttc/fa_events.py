"""Review round 3 A1: event-level false alarms (warning onsets) next to frame-level, for the pre-registered rule and the old rule.
Pools: dev car-following (v6 + safegap, used for selection -> in-sample) and inside FCW v2 test episodes (held-out).
False-alarm frame = warning frame with GT TTC > 5 s or not closing (same definition as warn_rule_grid.py).
False-alarm onset = warning rising edge (False->True) whose frame is a false-alarm frame.
  python fa_events.py --fcw2 <gt> <runs> --fa v6_gt v6_runs --fa sg_gt sg_runs --fa-glob '*_carla' --fa-exclude _fps0 --out fa_events_v1.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from warn_rule_grid import load_eps, warns  # noqa: E402

RULES = [("E4_kalman_logh_cv", 3.5, 2, "pre_registered"), ("E2_scale_theilsen_1s", 3.0, 3, "old")]


def fa_stats(eps, est, thr, deb):
    frames = fa_frames = onsets = 0
    for e in eps:
        w = warns(e, est, thr, deb)
        frames += len(e)
        for i, (x, ww) in enumerate(zip(e, w)):
            bad = ww and (x["gt_ttc"] > 5 or not x["closing"])
            fa_frames += bad
            onsets += bad and (i == 0 or not w[i - 1])
    minutes = frames * 0.1 / 60
    return {"episodes": len(eps), "minutes": round(minutes, 2), "fa_frames": fa_frames, "fa_onsets": onsets,
            "fa_frames_per_min": fa_frames / minutes if minutes else None, "fa_onsets_per_min": onsets / minutes if minutes else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fcw2", nargs=2, required=True)
    ap.add_argument("--fa", nargs=2, action="append", default=[]); ap.add_argument("--fa-glob", default="*"); ap.add_argument("--fa-exclude", default=None)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit("exists")
    fcw2 = load_eps(*a.fcw2)
    dev = [e for g, r in a.fa for e in load_eps(g, r, a.fa_glob if "safegap" in r else "*", a.fa_exclude if "safegap" in r else None)]
    doc = {"schema": "fcw-fa-events-v1", "definition": __doc__.strip().splitlines()[2:4], "rules": {}}
    for est, thr, deb, name in RULES:
        doc["rules"][name] = {"estimator": est, "threshold_s": thr, "debounce": deb,
                              "dev_car_following_in_sample": fa_stats(dev, est, thr, deb), "fcw_v2_test_in_episode": fa_stats(fcw2, est, thr, deb)}
    a.out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(doc["rules"], indent=1))


if __name__ == "__main__":
    main()
