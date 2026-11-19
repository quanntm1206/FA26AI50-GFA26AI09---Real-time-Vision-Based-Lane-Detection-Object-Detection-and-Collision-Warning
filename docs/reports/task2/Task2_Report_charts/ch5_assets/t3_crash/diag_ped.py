"""Why does the selected rule never warn on PED test? Compare dev vs test PED runtime outputs (detections, relations, lead, ttc)."""
import collections, glob, json, os
for tag in ("dev_ped", "test_ped"):
    runs = sorted(glob.glob(os.path.expanduser(f"~/crash_outputs/{tag}/*")))
    agg = collections.Counter(); rel = collections.Counter(); cls = collections.Counter(); lead = ttc = warn = frames = 0
    for d in runs:
        p = d + "/runtime/parallel"
        for l in open(p + "/track_frames.jsonl"):
            t = json.loads(l); agg.update(x.get("label") for x in t.get("detections", []))
        for l in open(p + "/track_range_risk.jsonl"):
            r = json.loads(l); rel[(r.get("lane_relation") or {}).get("relation")] += 1; cls[r.get("broad_class")] += 1
        fp = p + "/fcw_frames.jsonl"
        if os.path.exists(fp):
            for l in open(fp):
                f = json.loads(l); frames += 1; lead += f["lead_track_id"] is not None
                ttc += f["ttc_scale_s"] is not None and f["ttc_scale_s"] < 3.5; warn += bool(f["warning"])
    print(tag, "runs", len(runs), "det labels", agg.most_common(5), "risk relation", rel.most_common(4), "risk class", cls.most_common(4),
          "fcw frames", frames, "lead", lead, "ttc<3.5", ttc, "warn", warn)
