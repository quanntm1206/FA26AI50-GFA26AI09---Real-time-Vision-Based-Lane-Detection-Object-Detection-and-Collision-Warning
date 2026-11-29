"""amendment 14 step 5: golden fixture for the Kotlin port of Khang's D5 depth (dtt.v13.online.OnlineDepth mode "math").

Feeds the real rows (predicted == 0) of a phone run's tracks.csv, frame by frame in frame_id order, through OnlineDepth(deploy, "math",
deploy["ekf_params"], fps) with the app's A73 intrinsics (fy = fx = 2663.16 * W / 4000, cx = W / 2, cy = H / 2, 1920 x 1080) and records per
frame the inputs (t, objects: track_id, prior class, box), the D4 depth and sigma_log of every object under the parameters in force
(LD.depth_rungs with the depth object's current P, before the frame's calibration update is applied) and the D5 output z, plus the
ground-cue offsets of every mode after each frame (label-free self-calibration: min_dets detections, every calib_every_frames frames).
No image is needed (mode "math" uses boxes only). The fixture holds boxes only (no pixels).

  python scripts/phone/make_d5_golden.py --run <run dir> --dtt D:/FA26AI71_pipe/Distance_TTC_v2 --from-s 316 --to-s 420 \
      --out apps/android/app/src/testProto/resources/d5_golden.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v13_replay import CLS, REF_FY, REF_WIDTH  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--dtt", type=Path, required=True)
    ap.add_argument("--from-s", type=float, default=316.0)
    ap.add_argument("--to-s", type=float, default=420.0)
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    sys.path.insert(0, str(a.dtt / "src"))
    from dtt.v12 import ladder as LD
    from dtt.v13 import online as ON
    dep = ON.load_deploy(a.dtt / "results" / "v13_deploy" / "deploy.json")
    W, H = 1920, 1080
    fy = REF_FY * W / REF_WIDTH
    cam = dict(fx=fy, fy=fy, cx=W / 2.0, cy=H / 2.0, img_w=W, img_h=H)
    od = ON.OnlineDepth(dep, "math", dep["ekf_params"], fps=a.fps)
    tr = pd.read_csv(a.run / "tracks.csv")
    tr = tr[(tr.predicted == 0) & (tr.video_ms >= a.from_s * 1000) & (tr.video_ms < a.to_s * 1000)]
    frames = []
    for _, g in tr.groupby("frame_id", sort=True):
        t = g.video_ms.iloc[0] / 1000.0
        objs = [dict(track_id=int(r.track_id), prior_cls=CLS.get(r.cls, "Car"), box=[float(r.x1), float(r.y1), float(r.x2), float(r.y2)])
                for r in g.itertuples()]
        b = ON.boxes_frame(objs, cam)
        od._calibrate(b)                       # same order as OnlineDepth.update: calibrate, then D4 with the updated P
        z4, s4 = LD.depth_rungs(b, od.P, ("D4",))["D4"]
        od._calibrate = lambda _b: None        # update() must not calibrate twice for this frame
        z5 = [z for z, _ in od.update(t, objs, cam)]
        del od._calibrate
        frames.append({"t": t, "objs": [[o["track_id"], o["prior_cls"], *o["box"]] for o in objs],
                       "d4": [[float(z), float(s)] for z, s in zip(z4, s4)], "d5": [float(z) for z in z5],
                       "offsets": {m: dict(v["offsets"]) for m, v in od.P["modes"].items()}, "calibrated": od.calibrated})
        od.prune(t, 1.0)
    out = {"about": __doc__.split("\n\n")[0], "run": str(a.run), "window_s": [a.from_s, a.to_s], "fps": a.fps, "cam": cam,
           "deploy_depth": dep["depth"], "frames": frames}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, separators=(",", ":"), default=lambda o: None if isinstance(o, float) and not np.isfinite(o) else o),
                     encoding="utf-8")
    n = sum(len(f["objs"]) for f in frames)
    first_cal = next((i for i, f in enumerate(frames) if f["calibrated"]), None)
    print(json.dumps({"frames": len(frames), "objects": n, "first_calibrated_frame": first_cal, "bytes": a.out.stat().st_size}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
