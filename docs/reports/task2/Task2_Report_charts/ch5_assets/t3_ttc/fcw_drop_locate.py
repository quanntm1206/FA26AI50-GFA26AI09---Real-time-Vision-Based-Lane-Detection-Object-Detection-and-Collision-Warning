"""Locate dropped frames per fcwrt run and compare with first TTC diff (report-only)."""
import glob, json, os
o = os.path.expanduser("~/fcwrt_outputs")
chk = json.load(open("/mnt/e/FA26AI71_Quan/artifacts/t3_ttc_fcw_carla_20261016/fcw_runtime_check_v1.json"))
first = {e["episode"]: (e["first_diff"][0][0] if e["first_diff"] else None) for e in chk["episodes"]}
for d in sorted(glob.glob(f"{o}/*_par_*_fcwrt")):
    ids = [json.loads(l)["frame_id"] for l in open(f"{d}/runtime/parallel/fcw_frames.jsonl")]
    ep = ids[0].rsplit("_", 1)[0]; n = sorted(int(i.rsplit("_", 1)[1]) for i in ids)
    gaps = [b for a, b in zip(n, n[1:]) if b - a > 1]
    print(ep[:32], "gaps_after_drop_at", gaps, "first_ttc_diff", first.get(ep))
