"""Per-map crossing F1 with counts and episode-bootstrap CI95 for the one-shot CARLA maps (read-only).

Reads <run>/<map>_metrics_FT1r4_v1.json (strata.all + per_episode) and <run>/<map>_ci_v1.json
(bootstrap over episodes, 2000 resamples, seed 17). Writes carla_map_ci.json.
"""
import json
from pathlib import Path

B = "E:/FA26AI71_Quan/artifacts/lane/intrusion_next/"
MAPS = {"Town12": "dm_town12_oneshot_20261003/town12", "Town11": "dp_town11_oneshot_20261003/town11",
        "Town13": "ds_town13_oneshot_20261003/town13", "Town13x": "du_town13x_oneshot_20261003/town13x"}
out = {}
for name, p in MAPS.items():
    m = json.load(open(B + p + "_metrics_FT1r4_v1.json", encoding="utf-8-sig"))
    ci = json.load(open(B + p + "_ci_v1.json", encoding="utf-8-sig"))
    a = m["strata"]["all"]
    eps = m["per_episode"]
    out[name] = {"f1": a["f1"], "ci95_f1": ci["ci95"]["f1"], "ci_unit": ci["unit"], "n_boot": ci["n_boot"],
                 "tp": a["tp"], "fp": a["fp"], "fn": a["fn"], "labeled_frames": a["labeled_frames"],
                 "covered_frames": a["covered_frames"], "n_episodes": len(eps),
                 "n_crossing_episodes": sum(1 for e in eps if e["tp"] + e["fn"] > 0),
                 "f1_left": m["strata"].get("side=left", {}).get("f1"),
                 "f1_right": m["strata"].get("side=right", {}).get("f1")}
json.dump(out, open(Path(__file__).with_suffix(".json"), "w", encoding="utf-8"), indent=1)
for k, v in out.items():
    print(k, {x: (round(y, 3) if isinstance(y, float) else y) for x, y in v.items() if x != "ci95_f1"},
          [round(c, 3) for c in v["ci95_f1"]])
