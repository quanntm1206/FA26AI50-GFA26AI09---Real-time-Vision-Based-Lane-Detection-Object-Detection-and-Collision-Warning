"""Online (frame-by-frame) depth and TTC for the ADAS pipeline: the chosen v12/v13 methods, two modes each.

  depth  math  = D5: D4 (V2-M near-face height cue + self-calibrated ground cue + truncation handling, inverse-variance log fusion)
                 filtered per track by TrackDepth (HybridEKF on ln Z);
         model = L2-int8: camera-invariant residual head (ONNX) on top of D4 (frame level, no track filter: as evaluated in v12).
  ttc    math  = T3: MultiCueEKF (EKF-h on ln box height) + KLT feature-pair scale cue between consecutive frames;
         model = T-M: the same EKF with the OX-S net cue (ONNX) instead of KLT.

Self-calibration (label-free, per camera): the ground-cue offset is re-estimated from the detections seen so far
(dtt.v12.ladder.self_calibrate) every `calib_every` frames once `min_dets` detections are buffered; before that the KITTI-train
offsets are used. A FIXED parameter set can be passed instead (parity tests / offline replay).

The deploy bundle (results/v13_deploy/deploy.json) names the parameter files and ONNX models; nothing is hardcoded here."""

import json
import math
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

from ..ttc_multi import MultiCueEKF
from ..v11 import head as HD
from ..v12 import klt_scale as KS
from ..v12 import l2 as L2
from ..v12 import ladder as LD
from . import oxs as OX

CAM_KEYS = ("fx", "fy", "cx", "cy", "img_w", "img_h")
IMNET_MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 3, 1, 1)
IMNET_STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 3, 1, 1)


def load_deploy(path) -> dict:
    """deploy.json with every relative path resolved against its folder."""
    path = Path(path)
    d = json.loads(path.read_text(encoding="utf-8"))

    def res(v):
        if isinstance(v, dict):
            return {k: res(x) for k, x in v.items()}
        if isinstance(v, str) and (v.endswith(".json") or v.endswith(".onnx")):
            return str((path.parent / v).resolve())
        return v

    return res(d)


DEFAULT_H = 1.6  # m, prior height of an unknown class (same default as dtt.v12.evalkit.run_track_methods)


def load_priors(deploy) -> dict:
    """KITTI prior class -> V2-M near-face height (m), the z_hint of the EKFs (as the offline evaluation)."""
    d = json.loads(Path(deploy["priors_json"]).read_text(encoding="utf-8"))
    return {k: float(v) for k, v in d.get("priors", d).items()}


def ort_session(path, threads=1):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def boxes_frame(objs, cam) -> pd.DataFrame:
    b = pd.DataFrame(
        [dict(zip(("x1", "y1", "x2", "y2"), map(float, o["box"]))) for o in objs]
    )
    b["cls"] = [o["prior_cls"] for o in objs]
    for k in CAM_KEYS:
        b[k] = float(cam[k])
    b["horizon_row"] = (
        np.nan
    )  # D4 uses the principal-point horizon (v12 protocol: d4 horizon_source = cy)
    return b


class OnlineDepth:
    def __init__(
        self,
        deploy: dict,
        mode: str,
        ekf_p: dict,
        fps: float,
        fixed_params: dict = None,
        threads: int = 1,
    ):
        assert mode in ("math", "model")
        self.mode, self.dep = mode, deploy
        self.P0 = json.loads(Path(deploy["ladder_params"]).read_text(encoding="utf-8"))
        self.P = fixed_params or self.P0
        self.fixed = fixed_params is not None
        c = deploy["depth"]
        self.calib_every, self.min_dets = (
            int(c["calib_every_frames"]),
            int(c["min_dets"]),
        )
        self.buf = deque(maxlen=int(c["calib_window"]))
        self.n_frames, self.calibrated = 0, False
        self.kappa, self.floor = c["d5_kappa"], c["d5_floor"]
        self.ekf_p, self.alpha_dt = ekf_p, 1.0 / fps
        self.tracks = {}
        self.prio = load_priors(deploy)
        self.sess = ort_session(deploy["l2_onnx"], threads) if mode == "model" else None

    def _calibrate(self, b):
        if self.fixed:
            return
        self.buf.extend(
            b[["x1", "y1", "x2", "y2", "cls", *CAM_KEYS, "horizon_row"]].to_dict(
                "records"
            )
        )
        self.n_frames += 1
        if len(self.buf) >= self.min_dets and (
            not self.calibrated or self.n_frames % self.calib_every == 0
        ):
            self.P = LD.self_calibrate(
                self.P0, pd.DataFrame(list(self.buf)), min_dets=self.min_dets
            )
            self.calibrated = True

    def update(self, t: float, objs: list, cam: dict, rgb=None) -> list:
        """objs: dicts with track_id, prior_cls (KITTI prior class), box. Returns [(z, sigma or nan)] in the same order."""
        if not objs:
            return []
        b = boxes_frame(objs, cam)
        self._calibrate(b)
        z4, s4 = LD.depth_rungs(b, self.P, ("D4",))["D4"]
        if self.mode == "math":
            out = []
            for o, z, s, r in zip(objs, z4, s4, b.itertuples()):
                f = self.tracks.get(o["track_id"])
                if f is None:
                    f = self.tracks[o["track_id"]] = [
                        LD.TrackDepth(
                            self.ekf_p, self.kappa, self.floor, alpha_dt=self.alpha_dt
                        ),
                        t,
                    ]
                f[1] = t
                h = max(r.y2 - r.y1, 1.0)
                hint = cam["fy"] * self.prio.get(r.cls, DEFAULT_H) / h
                st = f[0].step(t, max(r.x2 - r.x1, 1.0), h, hint, z, s)
                out.append(
                    (float(st["z"]) if np.isfinite(st["z"]) else float(z), float(s))
                )
            return out
        a = {k: b[k].to_numpy(float) for k in L2.KEYS}
        a["cls"] = b.cls.to_numpy()
        g, zb = L2.geom_v12(a, self.P, "D4")
        crops = np.stack([HD.crop_box(rgb, o["box"]) for o in objs]).astype(np.float32)
        img = (crops.transpose(0, 3, 1, 2) / 255.0 - IMNET_MEAN) / IMNET_STD
        r = self.sess.run(
            None, {"img": img.astype(np.float32), "geom": g.astype(np.float32)}
        )[0][:, 0]
        return [(float(z), float("nan")) for z in HD.apply_residual(zb, r)]

    def prune(self, t_now: float, max_age_s: float):
        for k in [k for k, v in self.tracks.items() if t_now - v[1] > max_age_s]:
            del self.tracks[k]


class OnlineTTC:
    def __init__(
        self, deploy: dict, mode: str, ekf_p: dict, min_age: int, threads: int = 1
    ):
        assert mode in ("math", "model")
        self.mode, self.ekf_p, self.min_age = mode, ekf_p, min_age
        c = deploy["ttc"][mode]
        self.sig_scale, self.sig_floor, self.gate = (
            c["sigma_scale"],
            c["sigma_floor"],
            c["gate_nis"],
        )
        self.tracks = {}  # tid -> [MultiCueEKF, last t, last box]
        self.prio = load_priors(deploy)
        self.prev = None  # (t, image) of the previous processed frame
        if mode == "model":
            self.sess = ort_session(deploy["oxs_onnx"], threads)
            self.oxs_p = dict(OX.DEFAULT, **deploy["oxs"]["p"])
            self.pad, self.net_sigma = (
                deploy["oxs"]["crop_pad"],
                deploy["oxs"]["sigma_scale"],
            )
            self.min_box = deploy["oxs"]["min_box_px"]

    def _cues(self, objs, img):
        """{track_id: (logtau, sd)} between the previous frame and this one (gap 1)."""
        if self.prev is None:
            return {}
        _, img0 = self.prev
        pairs = [
            (o, self.tracks[o["track_id"]][2])
            for o in objs
            if o["track_id"] in self.tracks
        ]
        if not pairs:
            return {}
        if self.mode == "math":
            out = {}
            for o, b0 in pairs:
                r = KS.klt_scale(img0, img, b0)
                out[o["track_id"]] = (KS.logtau_of(r) if r["ok"] else np.nan, r["sd"])
            return out
        sel = [
            (o, b0) for o, b0 in pairs if (o["box"][3] - o["box"][1]) >= self.min_box
        ]
        if not sel:
            return {}
        E, Lc = zip(
            *[
                OX.pair_crops(
                    img0,
                    img,
                    np.asarray(b0, float),
                    np.asarray(o["box"], float),
                    self.pad,
                    self.oxs_p,
                )
                for o, b0 in sel
            ]
        )
        e = np.stack(E).transpose(0, 3, 1, 2).astype(np.float32) / 255.0
        lt = np.stack(Lc).transpose(0, 3, 1, 2).astype(np.float32) / 255.0
        o_ = self.sess.run(None, {"earlier": e, "later": lt})[0]
        nb = o_.shape[1] - 2
        return {
            o["track_id"]: (
                float(o_[i, nb]),
                float(math.exp(o_[i, nb + 1]) * self.net_sigma),
            )
            for i, (o, _) in enumerate(sel)
        }

    def update(self, t: float, objs: list, fy: float, image) -> list:
        """image: gray uint8 (math) or RGB uint8 (model) of this frame. Returns [rate 1/TTC (1/s) or nan] per object."""
        cues = self._cues(objs, image)
        out = []
        for o in objs:
            tid = o["track_id"]
            st = self.tracks.get(tid)
            if st is None:
                st = self.tracks[tid] = [MultiCueEKF(self.ekf_p, self.gate), None, None]
            x1, y1, x2, y2 = o["box"]
            h, w = max(y2 - y1, 1.0), max(x2 - x1, 1.0)
            cl = []
            c = cues.get(tid)
            if (
                c is not None
                and st[1] is not None
                and np.isfinite(c[0])
                and np.isfinite(c[1])
            ):
                cl.append(
                    (
                        1,
                        float(c[0]),
                        float(np.hypot(c[1] * self.sig_scale, self.sig_floor)),
                        float(t - st[1]),
                    )
                )
            z_hint = fy * self.prio.get(o["prior_cls"], DEFAULT_H) / h  # scales the EKF process noise (as dtt.v12.evalkit)
            r = st[0].step(t, w, h, z_hint, True, cl)
            st[1], st[2] = t, list(o["box"])
            out.append(r["r"] if r["age"] >= self.min_age else float("nan"))
        self.prev = (t, image)
        return out

    def prune(self, t_now: float, max_age_s: float):
        for k in [
            k
            for k, v in self.tracks.items()
            if v[1] is not None and t_now - v[1] > max_age_s
        ]:
            del self.tracks[k]
