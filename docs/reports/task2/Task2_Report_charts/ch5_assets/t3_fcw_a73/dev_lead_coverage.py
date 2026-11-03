"""DEV clips only (090054/100056/122655): share of frames that would get a lead with the corridor fallback (bin == 'ego' when lane_relation UNKNOWN).
Coverage only; no warnings computed here (design has no free parameter)."""
import collections, glob, json, os
out = {}
for d in sorted(glob.glob(os.path.expanduser("~/fcwa73_outputs/*_fcwa73"))):
    p = d + "/runtime/parallel"
    bins = {}
    for l in open(p + "/corridor_frames.jsonl"):
        r = json.loads(l)
        bins[r["frame_id"]] = {str(a["track_id"]): a["bin"] for a in r.get("assignments", []) if a.get("track_id") is not None}
    risk = collections.defaultdict(list)
    for l in open(p + "/track_range_risk.jsonl"):
        r = json.loads(l); risk[r["frame_id"]].append(r)
    frames = len(bins); lead = 0; bc = collections.Counter()
    for fid, b in bins.items():
        bc.update(b.values())
        if any(b.get(str(r["track_id"])) == "ego" and (r.get("fused") or {}).get("range_longitudinal_m") is not None for r in risk.get(fid, [])):
            lead += 1
    out[os.path.basename(d)] = {"frames": frames, "frames_with_corridor_lead": lead, "bin_counts": dict(bc)}
print(json.dumps(out, indent=1))
json.dump(out, open("/mnt/e/FA26AI71_Quan/artifacts/fcw_a73_fa_20261016/dev_lead_coverage_v1.json", "w"), indent=1)
