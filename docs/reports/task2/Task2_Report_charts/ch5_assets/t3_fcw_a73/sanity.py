"""Sanity for zero warnings: share of frames with a lead, TTC distribution, lowest TTC frames (to view)."""
import glob, json, os
import numpy as np
o = os.path.expanduser("~/fcwa73_outputs"); out = {}
for d in sorted(glob.glob(f"{o}/*_par_*_fcwa73")):
    rows = [json.loads(l) for l in open(f"{d}/runtime/parallel/fcw_frames.jsonl")]
    clip = rows[0]["frame_id"].rsplit("_", 1)[0]
    lead = [r for r in rows if r["lead_track_id"] is not None]
    t = [r for r in lead if r["ttc_scale_s"] is not None]
    v = np.array([r["ttc_scale_s"] for r in t]) if t else np.array([])
    low = sorted(t, key=lambda r: r["ttc_scale_s"])[:5]
    out[clip] = {"frames": len(rows), "frames_with_lead": len(lead), "frames_with_ttc": len(t),
                 "ttc_lt_5s": int((v < 5).sum()), "ttc_lt_3.5s": int((v < 3.5).sum()), "ttc_p05": float(np.percentile(v, 5)) if len(v) else None,
                 "lowest": [(r["frame_id"], round(r["ttc_scale_s"], 2)) for r in low], "distinct_leads": len({r["lead_track_id"] for r in lead})}
print(json.dumps(out, indent=1))
json.dump(out, open("/mnt/e/FA26AI71_Quan/artifacts/fcw_a73_fa_20261016/sanity_v1.json", "w"), indent=1)
