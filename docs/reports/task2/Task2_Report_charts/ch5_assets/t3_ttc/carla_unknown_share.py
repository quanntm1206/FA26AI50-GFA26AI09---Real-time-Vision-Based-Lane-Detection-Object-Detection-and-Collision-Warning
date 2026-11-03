"""Share of hook rows with lane relation UNKNOWN on the FCW v2 runtime51 runs (does the corridor fallback matter on CARLA?)."""
import collections, glob, json, os
c = collections.Counter(); inpath_none = 0; n = 0
for d in glob.glob(os.path.expanduser("~/fcwrt51_outputs/*_fcwrt51")):
    for l in open(d + "/runtime/parallel/track_range_risk.jsonl"):
        r = json.loads(l); n += 1
        c[(r.get("lane_relation") or {}).get("relation")] += 1
        inpath_none += (r.get("risk") or {}).get("in_ego_path") is None
out = {"rows": n, "relation": dict(c), "in_ego_path_none": inpath_none}
print(out)
json.dump(out, open("/mnt/e/FA26AI71_Quan/artifacts/t3_ttc_fcw_carla_20261016/carla_unknown_share_v1.json", "w"), indent=1)
