"""Parity of the phone depth/TTC port with the Python reference on the boxes the phone logged (app_test_protocol_v1).

For every KITTI replay run with range v2m/fuc or ttc ls5/ekf_h: replay the run's tracks.csv (frame order, frame index =
rint(video_ms * 10 / 1000)) through ADAS_Pipeline_v1 RangeTTC + GroundFusion on Distance_TTC_v2 dtt (same loader as the
golden, make_depth_ttc_golden.py) and compare range_m (minus bumper 0) and ttc_s. PASS when >= 99 % of the compared
object-frames have |d range| <= 1e-3 relative and |d TTC| <= 1e-3 s (both absent counts as equal). Arithmetic check only.

  python scripts/phone/depth_ttc_parity.py --runs E:/adastest_data/runs/groupB --manifest E:/adastest_data/kitti_replay/kitti_replay_manifest.json \
      --repo <team repo> --dtt "E:/Đồ án/Distance_TTC_v2" --out docs/reports/app/depth_ttc_parity_v1.json
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_depth_ttc_golden import CLASS_TO_PRIOR, load_reference, pipeline_cfg  # noqa: E402

REL_TOL, TTC_TOL, PASS_FRAC = 1e-3, 1e-3, 0.99


def same(a, b, tol, rel: bool) -> bool:
    na = a is None or (isinstance(a, float) and math.isnan(a))
    nb = b is None or (isinstance(b, float) and math.isnan(b))
    if na or nb:
        return na and nb
    return abs(a - b) <= (tol * max(abs(b), 1e-9) if rel else tol)


def run_parity(RangeTTC, dtt_root: Path, tracks: pd.DataFrame, rc: dict, clip: dict) -> dict:
    filt = rc["ttc"] if rc["ttc"] in ("ls5", "ekf_h") else "ls5"
    rt = RangeTTC(pipeline_cfg(dtt_root, filt, float(rc.get("cam_h") or clip["cam_h"])), float(rc["fy"]), float(rc["cy"]))
    bumper = float(rc.get("bumper_m") or 0.0)
    n, ok_r, ok_t = 0, 0, 0
    worst = {"range": 0.0, "ttc": 0.0}
    for fid, g in tracks[tracks.cls.isin(CLASS_TO_PRIOR)].groupby("frame_id", sort=True):
        frame = int(round(g.video_ms.iloc[0] * 10 / 1000.0))
        # the phone ranges the Float box (DetBox); tracks.csv holds its shortest decimal repr -> back to the same float32 value
        objs = [{"track_id": int(r.track_id), "cls": r.cls, "box": [float(np.float32(v)) for v in (r.x1, r.y1, r.x2, r.y2)]}
                for r in g.itertuples()]
        res = rt.update(frame, objs, img_h=int(clip["pad_h"]))
        for r, o in zip(g.itertuples(), res):
            n += 1
            if rc["range"] in ("v2m", "fuc"):
                ref = (o["z_m"] if rc["range"] == "fuc" else o.get("z_v2m_m", o["z_m"])) - bumper
                good = same(r.range_m, ref, REL_TOL, rel=True)
                ok_r += good
                if not good and isinstance(r.range_m, float) and not math.isnan(r.range_m):
                    worst["range"] = max(worst["range"], abs(r.range_m - ref) / max(abs(ref), 1e-9))
            else:
                ok_r += 1
            if rc["ttc"] in ("ls5", "ekf_h"):
                good = same(r.ttc_s, o["ttc_s"], TTC_TOL, rel=False)
                ok_t += good
                if not good and r.ttc_s == r.ttc_s and o["ttc_s"] is not None:
                    worst["ttc"] = max(worst["ttc"], abs(r.ttc_s - o["ttc_s"]))
            else:
                ok_t += 1
    frac_r, frac_t = (ok_r / n, ok_t / n) if n else (None, None)
    return {"n": n, "range_frac": frac_r, "ttc_frac": frac_t, "worst": worst,
            "pass": bool(n and frac_r >= PASS_FRAC and frac_t >= PASS_FRAC)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--dtt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    RangeTTC = load_reference(a.repo, a.dtt)
    clips = {c["seq"]: c for c in json.loads(a.manifest.read_text(encoding="utf-8"))["clips"]}
    out = []
    for run in sorted(a.runs.iterdir()):
        if not (run / "tracks.csv").is_file() or not (run / "headless.json").is_file():
            continue
        head = json.loads((run / "headless.json").read_text(encoding="utf-8"))
        rc = head.get("run_config") or {}
        seq = Path(head.get("video", "")).stem.replace("kitti_", "")
        if seq not in clips or (rc.get("range", "app") == "app" and rc.get("ttc", "app") == "app"):
            continue
        r = run_parity(RangeTTC, a.dtt, pd.read_csv(run / "tracks.csv"), rc, clips[seq])
        out.append({"run": run.name, "seq": seq, "range": rc["range"], "ttc": rc["ttc"], **r})
        print(run.name, seq, rc["range"], rc["ttc"], r["n"], r["range_frac"], r["ttc_frac"], "PASS" if r["pass"] else "FAIL")
    summary = {"version": "depth_ttc_parity_v1", "tolerance": {"range_rel": REL_TOL, "ttc_s": TTC_TOL, "pass_frac": PASS_FRAC},
               "runs": out, "all_pass": bool(out) and all(r["pass"] for r in out)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return 0 if summary["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
