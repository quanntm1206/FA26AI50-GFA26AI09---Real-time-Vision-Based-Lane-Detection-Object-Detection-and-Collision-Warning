"""v13 online module = the offline evaluation code, frame by frame:
depth math (fixed parameters) == ladder.depth_rungs D4 + TrackDepth (D5) of scripts/120;
TTC math == evalkit.run_track_methods T3 spec with the KLT cue computed on the same images."""

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dtt.v12 import evalkit as EK  # noqa: E402
from dtt.v12 import klt_scale as KS  # noqa: E402
from dtt.v12 import ladder as LD  # noqa: E402
from dtt.v13 import online as ON  # noqa: E402

P12 = json.loads((ROOT / "protocols" / "protocol_v12.json").read_text(encoding="utf-8"))
LADDER = ROOT / P12["ladder_params"]["path"]
PRIORS = ROOT / "protocols" / "priors_near_v2m.json"
EKF_P = {
    "sigma_e": 1.5,
    "sigma_a": 10.0,
    "sa_min": 0.05,
    "sa_max": 1.0,
    "sigma_l0": 0.05,
    "sigma_r0": 0.5,
    "gate_nis": 9.0,
    "max_skips": 3,
    "max_jump": 1.3,
    "max_gap_s": 0.25,
    "max_rT": 0.5,
    "min_age": 5,
}
CAM = dict(fx=721.5, fy=721.5, cx=609.6, cy=172.9, img_w=1242.0, img_h=375.0)
pytestmark = pytest.mark.skipif(
    not LADDER.exists(), reason="v12 ladder params not on disk"
)


def deploy():
    return dict(
        ladder_params=str(LADDER),
        priors_json=str(PRIORS),
        depth=dict(
            calib_every_frames=50,
            min_dets=200,
            calib_window=2000,
            d5_kappa=0.3,
            d5_floor=0.3,
        ),
        ttc=dict(min_age=5, math=dict(sigma_scale=4.0, sigma_floor=0.01, gate_nis=9.0)),
    )


def track(n=30, fps=10.0):
    """One approaching car: Z 30 -> 15 m, box from the pinhole model (+ small deterministic noise)."""
    rng = np.random.default_rng(3)
    out = []
    for i in range(n):
        z = 30.0 - 15.0 * i / n
        h, w = 721.5 * 1.5 / z, 721.5 * 1.7 / z
        y2 = 172.9 + 721.5 * 1.65 / z
        xc = 640 + rng.normal(0, 0.5)
        out.append(
            dict(
                track_id=1,
                prior_cls="Car",
                box=[xc - w / 2, y2 - h, xc + w / 2, y2 + rng.normal(0, 0.5)],
                t=i / fps,
            )
        )
    return out


def test_depth_math_matches_offline():
    P = json.loads(LADDER.read_text())
    od = ON.OnlineDepth(deploy(), "math", EKF_P, 10.0, fixed_params=P)
    tr = track()
    on = [od.update(o["t"], [o], CAM)[0][0] for o in tr]
    b = pd.DataFrame([dict(zip(("x1", "y1", "x2", "y2"), o["box"])) for o in tr])
    b["cls"] = "Car"
    for k, v in CAM.items():
        b[k] = v
    b["horizon_row"] = np.nan
    z4, s4 = LD.depth_rungs(b, P, ("D4",))["D4"]
    prio = json.loads(PRIORS.read_text())["priors"]
    f = LD.TrackDepth(EKF_P, 0.3, 0.3, alpha_dt=0.1)
    off = []
    for o, z, s in zip(tr, z4, s4):
        x1, y1, x2, y2 = o["box"]
        st = f.step(
            o["t"],
            max(x2 - x1, 1.0),
            max(y2 - y1, 1.0),
            CAM["fy"] * prio["Car"] / max(y2 - y1, 1.0),
            z,
            s,
        )
        off.append(st["z"] if np.isfinite(st["z"]) else z)
    assert np.allclose(on, off, rtol=1e-9, equal_nan=True)


def zoom_frames(n=12, z0=20.0, z1=14.0):
    rng = np.random.default_rng(5)
    base = cv2.resize(
        rng.integers(0, 255, (40, 60)).astype(np.uint8),
        (1242, 375),
        interpolation=cv2.INTER_CUBIC,
    )
    c = np.array([621.0, 187.0])
    frames, boxes = [], []
    for i in range(n):
        z = z0 + (z1 - z0) * i / (n - 1)
        s = z0 / z
        M = np.array([[s, 0, c[0] * (1 - s)], [0, s, c[1] * (1 - s)]], np.float32)
        frames.append(
            cv2.warpAffine(base, M, (1242, 375), borderMode=cv2.BORDER_REFLECT)
        )
        half = np.array([60.0, 45.0]) * s
        boxes.append([c[0] - half[0], c[1] - half[1], c[0] + half[0], c[1] + half[1]])
    return frames, boxes


def test_ttc_math_matches_offline():
    frames, boxes = zoom_frames()
    ot = ON.OnlineTTC(deploy(), "math", EKF_P, 5)
    t = [i / 10.0 for i in range(len(frames))]
    on = [
        ot.update(
            t[i],
            [dict(track_id=7, prior_cls="Car", box=boxes[i])],
            CAM["fy"],
            frames[i],
        )[0]
        for i in range(len(frames))
    ]
    cue = {}
    for i in range(1, len(frames)):
        r = KS.klt_scale(frames[i - 1], frames[i], boxes[i - 1])
        cue[(i, 1)] = (KS.logtau_of(r) if r["ok"] else np.nan, r["sd"])
    g = pd.DataFrame(
        dict(
            t=t,
            fidx=range(len(frames)),
            x1=[b[0] for b in boxes],
            y1=[b[1] for b in boxes],
            x2=[b[2] for b in boxes],
            y2=[b[3] for b in boxes],
            cls="Car",
        )
    )
    spec = {
        "T3": dict(kind="multi", cue="klt", sigma_scale=4.0, sigma_floor=0.01, gaps=[1])
    }
    prio = json.loads(PRIORS.read_text())["priors"]
    off = EK.run_track_methods(
        g, spec, EKF_P, CAM["fy"], prio, {"klt": cue}, 5, 10.0, 9.0
    )["T3"]
    assert np.allclose(on, off, rtol=1e-9, equal_nan=True)
    assert np.isfinite(on[-1]) and on[-1] > 0  # approaching: positive 1/TTC
    true_r = (20.0 - 14.0) / 1.1 / 14.0
    assert abs(on[-1] - true_r) / true_r < 0.35


BUNDLE = ROOT / "results" / "v13_deploy" / "deploy.json"


@pytest.mark.skipif(not BUNDLE.exists(), reason="deploy bundle not built")
def test_ttc_oxm_gaps_match_offline():
    """OX-M cue with gaps 1 and 2, a track that MISSES one frame: online == run_track_methods fed with the same net outputs."""
    dep = ON.load_deploy(BUNDLE)
    frames, boxes = zoom_frames(n=14)
    rgb = [cv2.cvtColor(f, cv2.COLOR_GRAY2RGB) for f in frames]
    present = [i for i in range(len(frames)) if i != 6]  # track absent at frame 6: no cue (t=7,k=1) nor (t=8,k=2)
    ot = ON.OnlineTTC(dep, "model", EKF_P, 5)
    t = [i / 10.0 for i in range(len(frames))]
    on = {}
    for i in range(len(frames)):
        objs = [dict(track_id=7, prior_cls="Car", box=boxes[i])] if i in present else []
        r = ot.update(t[i], objs, CAM["fy"], rgb[i])
        if objs:
            on[i] = r[0]
    net = ON.OnlineTTC(dep, "model", EKF_P, 5)
    cue = {}
    for i in present:
        for k in dep["ttc"]["model"]["gaps"]:
            if i - k in present:
                cue[(i, k)] = net._net([(rgb[i - k], boxes[i - k], rgb[i], boxes[i])])[0]
    g = pd.DataFrame(dict(t=[t[i] for i in present], fidx=present, x1=[boxes[i][0] for i in present], y1=[boxes[i][1] for i in present],
                          x2=[boxes[i][2] for i in present], y2=[boxes[i][3] for i in present], cls="Car"))
    m = dep["ttc"]["model"]
    spec = {"M": dict(kind="multi", cue="net", sigma_scale=m["sigma_scale"], sigma_floor=m["sigma_floor"], gaps=m["gaps"])}
    prio = json.loads(PRIORS.read_text())["priors"]
    off = EK.run_track_methods(g, spec, EKF_P, CAM["fy"], prio, {"net": cue}, 5, 10.0, 9.0)["M"]
    assert np.allclose([on[i] for i in present], off, rtol=1e-6, equal_nan=True)


@pytest.mark.skipif(not BUNDLE.exists(), reason="deploy bundle not built")
def test_depth_l1_runs():
    dep = ON.load_deploy(BUNDLE)
    od = ON.OnlineDepth(dep, "model", EKF_P, 10.0)
    frames, boxes = zoom_frames(n=4)
    out = od.update(0.0, [dict(track_id=1, prior_cls="Car", box=boxes[-1])], CAM, cv2.cvtColor(frames[-1], cv2.COLOR_GRAY2RGB))
    z = out[0][0]
    assert np.isfinite(z) and 1.0 < z < 200.0
