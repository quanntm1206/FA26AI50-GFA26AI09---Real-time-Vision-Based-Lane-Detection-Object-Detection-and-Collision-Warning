"""List --fcw-scale warning onsets on the A73 runs (protocol fcw_scale_a73_false_alarm_v1); copy onset frame + frame 1 s before for labelling."""
import glob, json, os, shutil
import sys; TAG = sys.argv[1] if len(sys.argv) > 1 else "fcwa73"; o = os.path.expanduser(f"~/{TAG}_outputs"); FR = "/mnt/e/FA26AI71_Quan/a73_10hz"; OUT = f"/mnt/e/FA26AI71_Quan/artifacts/fcw_a73_fa_20261016/onset_frames_{TAG}"
os.makedirs(OUT, exist_ok=True)
res = {"clips": []}
for d in sorted(glob.glob(f"{o}/*_par_*_{TAG}")):
    rows = [json.loads(l) for l in open(f"{d}/runtime/parallel/fcw_frames.jsonl")]
    rep = json.load(open(f"{d}/runtime/parallel/report.json"))["runs"]["parallel"]
    clip = rows[0]["frame_id"].rsplit("_", 1)[0]
    ons, prev = [], False
    for r in rows:
        if r["warning"] and not prev:
            ons.append({"frame_id": r["frame_id"], "lead_track_id": r["lead_track_id"], "ttc_scale_s": r["ttc_scale_s"], "lead_source_used": r.get("lead_source_used"),
                        "duration_frames": 0})
        if r["warning"] and ons:
            ons[-1]["duration_frames"] += 1
        prev = r["warning"]
    for x in ons:
        n = int(x["frame_id"].rsplit("_", 1)[1])
        for k, tag in ((n, "onset"), (max(1, n - 10), "m1s")):
            src = f"{FR}/{clip}/{clip}_{k:06d}.jpg"
            if os.path.exists(src):
                shutil.copy(src, f"{OUT}/{clip}_{n:06d}_{tag}.jpg")
    res["clips"].append({"clip": clip, "fused_frames": len(rows), "offered": rep.get("offered_frames"), "dropped": rep.get("dropped_frames"),
                         "minutes": len(rows) / 600, "warning_frames": sum(r["warning"] for r in rows), "frames_with_lead": sum(r["lead_track_id"] is not None for r in rows), "lead_by_corridor": sum(r.get("lead_source_used") == "corridor" for r in rows), "onsets": ons})
print(json.dumps(res, indent=1))
json.dump(res, open(f"/mnt/e/FA26AI71_Quan/artifacts/fcw_a73_fa_20261016/onsets_{TAG}.json", "w"), indent=1)
