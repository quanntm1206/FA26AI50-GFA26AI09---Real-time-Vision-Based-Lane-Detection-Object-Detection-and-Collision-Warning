"""Derive two small summary JSONs that the object report cites (inputs are local artifacts, not in git).
  python scripts/report/derive_object_summaries.py
1. D:/FA26AI71_d4/w4/fcw_clip_overlap_v1.json: for each A73 session replayed in the R1 FCW study (w4/fcw_r1.sh), how many
   frames of that session are eval fold A / eval fold B / silver pool / embargo in object_frames.jsonl. Fold B frames are the
   frames scored by the fold-A models (eval_all_B/scores/d4_foldA_s17_maskon_remapon.json); the other eval frames are fold A.
2. D:/FA26AI71_d4/phone_e5/stream_summary_v1.json: per-frame CLRNet time (lane_ms > 0) in the uncapped 10-min A73 streams
   with lane on (runs/stream/*_uncapped_attempt*/metrics.csv, laneoff runs excluded)."""
import csv, json, statistics
from collections import Counter
from pathlib import Path

D4 = Path("D:/FA26AI71_d4")
FRAMES = Path("E:/FA26AI71_Quan/artifacts/lane/a73_drive_20261004/objects_v2/object_frames.jsonl")
FOLD_B_SCORES = D4 / "eval_all_B/scores/d4_foldA_s17_maskon_remapon.json"
CLIPS = ["20261004_090054", "20261004_100056", "20261004_122655", "20261004_105903", "20261004_111903", "20261004_130656"]


def clip_overlap():
    fold_b = {f["frame_file"] for f in json.loads(FOLD_B_SCORES.read_text(encoding="utf-8"))["per_frame"]}
    counts = {c: Counter() for c in CLIPS}
    for line in FRAMES.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["session"] not in counts:
            continue
        split = r["split"]
        if split == "eval":
            split = "eval_foldB" if r["frame_file"] in fold_b else "eval_foldA"
        counts[r["session"]][split] += 1
    per = {c: dict(sorted(v.items())) for c, v in counts.items()}
    total = Counter()
    for v in counts.values():
        total.update(v)
    out = {"note": "frames per split for each A73 session replayed in the R1 FCW study (w4/fcw_r1.sh); fold B = frames scored by the fold-A models, other eval frames = fold A", "frames_file": str(FRAMES), "fold_b_from": str(FOLD_B_SCORES),
           "r1_runtime_run": "w2_r1_foldA_s17 (pipeline_material/object_r1/result_r1_seed17.json)",
           "clips": per, "total": dict(sorted(total.items()))}
    p = D4 / "w4/fcw_clip_overlap_v1.json"
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(p, out["total"])


def stream_lane():
    runs = {}
    for m in sorted((D4 / "phone_e5/runs/stream").glob("*_uncapped_attempt*/metrics.csv")):
        if "laneoff" in m.parent.name:
            continue
        with m.open(encoding="utf-8") as f:
            lane = [float(r["lane_ms"]) for r in csv.DictReader(f) if r["lane_ms"] and float(r["lane_ms"]) > 0]
        if lane:
            runs[m.parent.name] = {"lane_frames": len(lane), "lane_ms_p50": statistics.median(lane)}
    all_p50 = [v["lane_ms_p50"] for v in runs.values()]
    out = {"note": "CLRNet-R18 (app lane model) time per lane frame on the A73 (onnxruntime-android) in the app stream, uncapped thermal policy, "
                   "lane on; source runs/stream/*_uncapped_attempt*/metrics.csv, column lane_ms (> 0 only)",
           "runs": runs, "lane_ms_p50_min": min(all_p50), "lane_ms_p50_max": max(all_p50),
           "lane_ms_p50_median_over_runs": statistics.median(all_p50)}
    p = D4 / "phone_e5/stream_summary_v1.json"
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(p, {k: round(v, 1) for k, v in out.items() if k.startswith("lane_ms")})


if __name__ == "__main__":
    clip_overlap()
    stream_lane()
