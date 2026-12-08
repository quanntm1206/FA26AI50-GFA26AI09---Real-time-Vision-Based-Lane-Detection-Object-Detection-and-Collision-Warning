"""Online (frame-by-frame) depth and TTC for the ADAS pipeline: one math and one model method per module.

  depth  math        = D5: D4 (V2-M near-face height cue + self-calibrated ground cue + truncation handling, inverse-variance log
                       fusion) filtered per track by TrackDepth (HybridEKF on ln Z);
         model 'l1'  = L1 (v11 FUc+R): 3-seed ensemble residual head (ONNX) on the v11 FUc base — best model on Argoverse 2 (v13);
         model 'l2'  = L2-int8: camera-invariant residual head (ONNX) on D4 — best on nuScenes (v12).
  ttc    math        = T3: MultiCueEKF (EKF-h on ln box height) + KLT feature-pair scale cue (gap 1);
         model 'oxm' = EKF-h + OX-M net cue (gaps 1, 2) — best model on Argoverse 2 (v13);
         model 'oxs' = T-M: EKF-h + OX-S net cue (gap 1).
Which model is used is named in the deploy bundle (deploy['depth']['model'], deploy['ttc']['model']['cue']).

Pairing rule (= dtt.v12.evalkit.run_track_methods): a gap-k cue of a track at frame t exists only if the SAME track was present at
frame t-k; the earlier crop comes from frame t-k with that frame's box.

Self-calibration (label-free, per camera): ground-cue offsets are re-estimated from the detections seen so far every `calib_every`
frames once `min_dets` usable detections are buffered (D4: dtt.v12.ladder.self_calibrate; L1: dtt.v11.baselines.gp_offsets with the
KITTI-train offset kept for a camera that exists in KITTI train, as scripts/95 tracking_offsets). A FIXED parameter set can be passed
instead (parity tests / offline replay). Nothing is hardcoded: the deploy bundle (results/v13_deploy/deploy.json) names every file."""

import json
import math
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

from ..ttc_multi import MultiCueEKF
from ..v11 import baselines as B
from ..v11 import head as HD
from ..v12 import klt_scale as KS
from ..v12 import l2 as L2
from ..v12 import ladder as LD
from . import oxs as OX

CAM_KEYS = ("fx", "fy", "cx", "cy", "img_w", "img_h")
IMNET_MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 3, 1, 1)
IMNET_STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 3, 1, 1)
DEFAULT_H = 1.6  # m, prior height of an unknown class (same default as dtt.v12.evalkit.run_track_methods)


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


def head_input(rgb, objs):
    crops = np.stack([HD.crop_box(rgb, o["box"]) for o in objs]).astype(np.float32)
    return ((crops.transpose(0, 3, 1, 2) / 255.0 - IMNET_MEAN) / IMNET_STD).astype(
        np.float32
    )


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
        c = deploy["depth"]
        self.model = c.get("model", "l2") if mode == "model" else None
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
        self.fixed = fixed_params is not None
        if self.model == "l1":
            from ..config import load_config

            self.dcfg = load_config()
            self.fit = json.loads(
                Path(deploy["l1_fuc_fit"]).read_text(encoding="utf-8")
            )
            self.offsets = fixed_params or dict(self.fit["offsets"])
            self.sess = ort_session(deploy["l1_onnx"], threads)
        else:
            self.P0 = json.loads(
                Path(deploy["ladder_params"]).read_text(encoding="utf-8")
            )
            self.P = fixed_params or self.P0
            self.sess = (
                ort_session(deploy["l2_onnx"], threads) if self.model == "l2" else None
            )

    # ---- label-free camera calibration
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
            d = pd.DataFrame(list(self.buf))
            if self.model == "l1":
                f = self.fit
                own = B.gp_offsets(d, f["H"], self.dcfg, f["min_dets"], f["min_box_h"])
                self.offsets = {
                    k: (
                        f["offsets"][k]
                        if k in f["offsets"] and f["offsets"][k]["used"]
                        else v
                    )
                    for k, v in own.items()
                }
                for k, v in f["offsets"].items():
                    self.offsets.setdefault(k, v)
            else:
                self.P = LD.self_calibrate(self.P0, d, min_dets=self.min_dets)
            self.calibrated = True

    def update(self, t: float, objs: list, cam: dict, rgb=None) -> list:
        """objs: dicts with track_id, prior_cls (KITTI prior class), box. Returns [(z, sigma or nan)] in the same order."""
        if not objs:
            return []
        b = boxes_frame(objs, cam)
        self._calibrate(b)
        if self.model == "l1":
            f = self.fit
            z = B.apply_fuc(b, f["H"], self.offsets, f["cue_params"], self.dcfg)
            g = HD.geom_vector(
                b.x1,
                b.y1,
                b.x2,
                b.y2,
                b.cls,
                b.fx,
                b.fy,
                b.cx,
                b.cy,
                b.img_w,
                b.img_h,
                z,
            )
            r = self.sess.run(
                None, {"img": head_input(rgb, objs), "geom": np.asarray(g, np.float32)}
            )[0][:, 0]
            return [(float(v), float("nan")) for v in HD.apply_residual(z, r)]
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
        r = self.sess.run(
            None, {"img": head_input(rgb, objs), "geom": g.astype(np.float32)}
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
        self.cue = c.get("cue", "klt" if mode == "math" else "oxs")
        self.gaps = list(c.get("gaps", [1]))
        self.sig_scale, self.sig_floor, self.gate = (
            c["sigma_scale"],
            c["sigma_floor"],
            c["gate_nis"],
        )
        self.tracks = {}  # tid -> [MultiCueEKF, last t, {frame index: box}]
        self.prio = load_priors(deploy)
        self.frames = deque(
            maxlen=max(self.gaps)
        )  # (frame index, t, image) of the previous processed frames
        self.n = 0
        if self.cue in ("oxs", "oxm"):
            m = deploy[self.cue]
            self.sess = ort_session(deploy[f"{self.cue}_onnx"], threads)
            self.pad, self.net_sigma, self.min_box = (
                m["crop_pad"],
                m["sigma_scale"],
                m["min_box_px"],
            )
            self.oxs_p = dict(OX.DEFAULT, **m["p"]) if self.cue == "oxs" else None
            self.crop = m.get("crop")

    def _net(self, pairs):
        """pairs: [(img_e, box_e, img_l, box_l)] -> [(logtau, sd)]."""
        if self.cue == "oxs":
            E, Lc = zip(
                *[
                    OX.pair_crops(
                        ie,
                        il,
                        np.asarray(be, float),
                        np.asarray(bl, float),
                        self.pad,
                        self.oxs_p,
                    )
                    for ie, be, il, bl in pairs
                ]
            )
            feed = {"earlier": np.stack(E), "later": np.stack(Lc)}
        else:
            from ..ttcnet.data import pair_crops

            E, Lc = zip(
                *[
                    pair_crops(
                        ie,
                        il,
                        np.asarray(be, float),
                        np.asarray(bl, float),
                        self.pad,
                        self.crop,
                    )
                    for ie, be, il, bl in pairs
                ]
            )
            feed = {"a": np.stack(E), "b": np.stack(Lc)}
        feed = {
            k: v.transpose(0, 3, 1, 2).astype(np.float32) / 255.0
            for k, v in feed.items()
        }
        o = self.sess.run(None, feed)[0]
        if self.cue == "oxs":
            nb = o.shape[1] - 2
            mu, ls = o[:, nb], o[:, nb + 1]
        else:
            mu, ls = o[:, 0], o[:, 1]
        return [
            (float(m_), float(math.exp(s_) * self.net_sigma)) for m_, s_ in zip(mu, ls)
        ]

    def _cues(self, objs, img):
        """{(track_id, k): (logtau, sd, t_earlier)} for every gap k whose earlier frame holds the same track."""
        out, jobs = {}, []
        for k in self.gaps:
            if len(self.frames) < k:
                continue
            fi, tk, imk = self.frames[-k]
            if fi != self.n - k:
                continue
            for o in objs:
                st = self.tracks.get(o["track_id"])
                if st is None or fi not in st[2]:
                    continue
                if self.cue == "klt":
                    r = KS.klt_scale(imk, img, st[2][fi])
                    out[(o["track_id"], k)] = (
                        KS.logtau_of(r) if r["ok"] else np.nan,
                        r["sd"],
                        tk,
                    )
                elif (o["box"][3] - o["box"][1]) >= self.min_box:
                    jobs.append(
                        ((o["track_id"], k, tk), (imk, st[2][fi], img, o["box"]))
                    )
        if jobs:
            for key, (lt, sd) in zip(
                [j[0] for j in jobs], self._net([j[1] for j in jobs])
            ):
                out[(key[0], key[1])] = (lt, sd, key[2])
        return out

    def update(self, t: float, objs: list, fy: float, image) -> list:
        """image: gray uint8 (klt) or RGB uint8 (net cues) of this frame. Returns [rate 1/TTC (1/s) or nan] per object."""
        cues = self._cues(objs, image)
        out = []
        for o in objs:
            tid = o["track_id"]
            st = self.tracks.get(tid)
            if st is None:
                st = self.tracks[tid] = [MultiCueEKF(self.ekf_p, self.gate), None, {}]
            x1, y1, x2, y2 = o["box"]
            h, w = max(y2 - y1, 1.0), max(x2 - x1, 1.0)
            cl = []
            for k in self.gaps:
                c = cues.get((tid, k))
                if c is not None and np.isfinite(c[0]) and np.isfinite(c[1]):
                    cl.append(
                        (
                            1,
                            float(c[0]),
                            float(np.hypot(c[1] * self.sig_scale, self.sig_floor)),
                            float(t - c[2]),
                        )
                    )
            z_hint = (
                fy * self.prio.get(o["prior_cls"], DEFAULT_H) / h
            )  # scales the EKF process noise (as dtt.v12.evalkit)
            r = st[0].step(t, w, h, z_hint, True, cl)
            st[1] = t
            st[2][self.n] = list(o["box"])
            for old in [f for f in st[2] if f <= self.n - max(self.gaps)]:
                del st[2][old]
            out.append(r["r"] if r["age"] >= self.min_age else float("nan"))
        self.frames.append((self.n, t, image))
        self.n += 1
        return out

    def prune(self, t_now: float, max_age_s: float):
        for k in [
            k
            for k, v in self.tracks.items()
            if v[1] is not None and t_now - v[1] > max_age_s
        ]:
            del self.tracks[k]
