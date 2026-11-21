"""amendment 15 step 4: golden fixtures for the Kotlin port of Khang's T3 TTC (dtt.v13.online.OnlineTTC mode "math": MultiCueEKF + KLT cue).

No dataset image is used: the frames are SYNTHETIC (seeded procedural texture). Three textured objects on a textured background, each with
its own scale rate (approaching fast, approaching slowly, static), are rendered on 320 x 180 gray frames at 10 fps; boxes are the exact
object rectangles. Outputs:
  <android-test-assets>/t3_golden/frame_XXX.png + t3_device.json  (device test, OpenCV 4.14 KLT on the phone):
      per frame the objects (track_id, prior_cls, box) and the Python results: klt[obj] = klt_scale(prev, cur, prev box) (logs, sd, ok,
      n_inl) and rate[obj] = OnlineTTC(math).update(...) (1/TTC or null);
  <unit-test-resources>/t3_unit.json  (JVM unit test, no OpenCV):
      robust: robust_log_scale cases (p0, p1 -> logs, sd, n_inl, ok) from the synthetic KLT points + edge cases;
      ekf:    MultiCueEKF sequences fed with the recorded (t, w, h, z_hint, cues) -> x, P diagonal, r, age after every step.
Python: cv2 version and dtt head are recorded (device KLT is compared with a tolerance; the unit parts must match to ~1e-9).

  python scripts/phone/make_t3_golden.py --dtt D:/FA26AI71_pipe/Distance_TTC_v2 \
      --device-out apps/android/app/src/androidTest/assets/t3_golden --unit-out apps/android/app/src/testProto/resources/t3_unit.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

W, H, N_FRAMES, FPS = 320, 180, 30, 10.0
FY = 300.0
OBJECTS = [  # track_id, prior class, centre (x, y), start size (w, h), scale factor per frame
    (1, "Car", (110.0, 100.0), (40.0, 30.0), 1.030),
    (2, "Truck", (230.0, 90.0), (36.0, 40.0), 1.010),
    (3, "Pedestrian", (290.0, 70.0), (18.0, 40.0), 1.000),
]


def texture(rng, h, w, blur):
    import cv2
    t = rng.integers(0, 256, (h, w), dtype=np.uint8)
    return cv2.GaussianBlur(t, (0, 0), blur)


def render(rng_seed: int):
    import cv2
    rng = np.random.default_rng(rng_seed)
    bg = texture(rng, H, W, 1.5)
    tex = {tid: texture(rng, 256, 256, 1.2) for tid, *_ in OBJECTS}
    frames, boxes = [], []
    for f in range(N_FRAMES):
        img = bg.copy()
        bx = []
        for tid, cls, (cx, cy), (w0, h0), s in OBJECTS:
            k = s ** f
            w, h = w0 * k, h0 * k
            x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
            # object texture mapped to the box (scale only, so KLT sees a pure expansion)
            M = np.array([[w / 256.0, 0, x1], [0, h / 256.0, y1]], np.float32)
            warped = cv2.warpAffine(tex[tid], M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            mask = cv2.warpAffine(np.full((256, 256), 255, np.uint8), M, (W, H), flags=cv2.INTER_NEAREST, borderValue=0)
            img[mask > 0] = warped[mask > 0]
            bx.append((tid, cls, [float(x1), float(y1), float(x2), float(y2)]))
        frames.append(img)
        boxes.append(bx)
    return frames, boxes


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--dtt", type=Path, required=True)
    ap.add_argument("--device-out", type=Path, required=True)
    ap.add_argument("--unit-out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=17)
    a = ap.parse_args(argv)
    import cv2
    sys.path.insert(0, str(a.dtt / "src"))
    from dtt.ttc_multi import MultiCueEKF
    from dtt.v12 import klt_scale as KS
    from dtt.v13 import online as ON
    dep = ON.load_deploy(a.dtt / "results" / "v13_deploy" / "deploy.json")
    frames, boxes = render(a.seed)
    a.device_out.mkdir(parents=True, exist_ok=True)
    ttc = ON.OnlineTTC(dep, "math", dep["ekf_params"], dep["ttc"]["min_age"])
    dev_frames, robust_cases, ekf_inputs = [], [], {tid: [] for tid, *_ in OBJECTS}
    for f, (img, bx) in enumerate(zip(frames, boxes)):
        cv2.imwrite(str(a.device_out / f"frame_{f:03d}.png"), img)
        t = f / FPS
        objs = [dict(track_id=tid, prior_cls=cls, box=b) for tid, cls, b in bx]
        klt = {}
        if f > 0:
            for (tid, _, b0) in boxes[f - 1]:
                r = KS.klt_scale(frames[f - 1], img, b0)
                klt[str(tid)] = {k: (float(v) if isinstance(v, (float, np.floating)) and np.isfinite(v) else (None if isinstance(v, (float, np.floating)) else v))
                                 for k, v in r.items() if k in ("logs", "sd", "ok", "n_inl", "n_pts", "n_klt")}
                # robust_log_scale inputs for the unit test: rerun the KLT part to get the matched points
                X0, Y0, X1, Y1 = KS.roi_of(img.shape, b0, KS.DEFAULT)
                r0, r1 = frames[f - 1][Y0:Y1, X0:X1], img[Y0:Y1, X0:X1]
                pts = cv2.goodFeaturesToTrack(r0, KS.DEFAULT["max_corners"], KS.DEFAULT["quality"], KS.DEFAULT["min_dist_px"],
                                              mask=KS.core_mask(r0.shape, (b0[0] - X0, b0[1] - Y0, b0[2] - X0, b0[3] - Y0), KS.DEFAULT["shrink"]))
                if pts is not None and len(robust_cases) < 40:
                    lk = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
                    nxt, st, _ = cv2.calcOpticalFlowPyrLK(r0, r1, pts, None, **lk)
                    back, st2, _ = cv2.calcOpticalFlowPyrLK(r1, r0, nxt, None, **lk)
                    good = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm((back - pts).reshape(-1, 2), axis=1) <= 1.0)
                    p0, p1 = pts.reshape(-1, 2)[good].astype(float), nxt.reshape(-1, 2)[good].astype(float)
                    rr = KS.robust_log_scale(p0, p1)
                    robust_cases.append({"p0": p0.tolist(), "p1": p1.tolist(), "logs": None if not rr["ok"] else float(rr["logs"]),
                                         "sd": None if not rr["ok"] else float(rr["sd"]), "n_inl": int(rr["n_inl"]), "ok": bool(rr["ok"])})
        # record the MultiCueEKF inputs exactly as OnlineTTC builds them (cue list per track) for the unit test
        cues = ttc._cues(objs, img)
        for o in objs:
            x1, y1, x2, y2 = o["box"]
            cl = []
            for k in ttc.gaps:
                c = cues.get((o["track_id"], k))
                if c is not None and np.isfinite(c[0]) and np.isfinite(c[1]):
                    cl.append([1, float(c[0]), float(np.hypot(c[1] * ttc.sig_scale, ttc.sig_floor)), float(t - c[2])])
            ekf_inputs[o["track_id"]].append({"t": t, "w": max(x2 - x1, 1.0), "h": max(y2 - y1, 1.0),
                                              "z_hint": FY * ttc.prio.get(o["prior_cls"], ON.DEFAULT_H) / max(y2 - y1, 1.0), "cues": cl})
        # restore: _cues has no side effect; update() recomputes them
        rates = ttc.update(t, objs, FY, img)
        dev_frames.append({"t": t, "objs": [[tid, cls, *b] for tid, cls, b in bx], "klt": klt,
                           "rate": [None if not np.isfinite(r) else float(r) for r in rates]})
    # MultiCueEKF expected outputs from the recorded inputs (independent instances, same params / gate)
    ekf_cases = []
    for tid, seq in ekf_inputs.items():
        e = MultiCueEKF(dep["ekf_params"], dep["ttc"]["math"]["gate_nis"])
        steps = []
        for s in seq:
            o = e.step(s["t"], s["w"], s["h"], s["z_hint"], True, [tuple(c) for c in s["cues"]])
            steps.append({**s, "r": float(o["r"]) if o.get("r") is not None and np.isfinite(o["r"]) else None, "age": int(o["age"]),
                          "x": None if e.x is None else [float(v) for v in e.x],
                          "p_diag": None if e.P is None else [float(e.P[0, 0]), float(e.P[1, 1])]})
        ekf_cases.append({"track_id": tid, "steps": steps})
    head = subprocess.run(["git", "-C", str(a.dtt), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    meta = {"about": __doc__.split("\n\n")[0], "synthetic": True, "seed": a.seed, "size": [W, H], "fps": FPS, "fy": FY, "cv2": cv2.__version__,
            "dtt_head": head, "klt_params": KS.DEFAULT, "ekf_params": dep["ekf_params"], "ttc_math": dep["ttc"]["math"],
            "min_age": dep["ttc"]["min_age"], "priors": {k: float(v) for k, v in ttc.prio.items()}, "default_h": ON.DEFAULT_H}
    (a.device_out / "t3_device.json").write_text(json.dumps({**meta, "frames": dev_frames}, indent=0), encoding="utf-8")
    a.unit_out.parent.mkdir(parents=True, exist_ok=True)
    a.unit_out.write_text(json.dumps({**meta, "robust": robust_cases, "ekf": ekf_cases}, indent=0), encoding="utf-8")
    ok_pairs = sum(1 for fr in dev_frames for v in fr["klt"].values() if v["ok"])
    n_rates = sum(1 for fr in dev_frames for r in fr["rate"] if r is not None)
    print(json.dumps({"frames": len(dev_frames), "klt_pairs_ok": ok_pairs, "robust_cases": len(robust_cases), "rates": n_rates,
                      "cv2": cv2.__version__}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
