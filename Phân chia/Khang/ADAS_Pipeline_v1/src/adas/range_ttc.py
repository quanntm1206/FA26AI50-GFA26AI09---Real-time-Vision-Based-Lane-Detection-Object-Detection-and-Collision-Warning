"""Distance + TTC + warning per tracked object, online (one frame at a time).

All maths comes from Khang's Distance_TTC_v2 (`dtt.ttc`, `dtt.ttc_kf`): Z = f_y * H / h (V2-M prior),
TTC by scale change, levels Safe / Warning / Critical. This module only keeps the per-track state.

ttc.filter (exp/range-v7, Distance_TTC_v2 protocol_v8_ttc_kf.json):
  ls5    least-squares slope of ln h over the last `window` frames (E1)
  ekf_h  (default) EKF on [ln h, 1/TTC], height-only measurement, NIS gate, warning hysteresis (v8 result: TTC jitter -48 %,
         MiD not different from ls5 on the eval sequences)
  ekf    same with (ln w + ln h)/2 (rejected in v8: box width also changes with yaw -> biased TTC)
range.vehicle_type.enabled: per-track body type (adas.vehicle_type) -> per-type height instead of the class prior.

v13 (exp/math-model-v13): two method families chosen by the Distance_TTC_v2 v12/v13 ladders (dtt.v13.online), selected by config:
  range.method  v2m (default, unchanged) | math (D5 = D4 fused cues + track Kalman) | model (the bundle's depth model: L1 ensemble residual head on FUc)
  ttc.method    filter (default: ttc.filter as above) | math (T3 = EKF-h + KLT scale cue) | model (EKF-h + the bundle's net cue: OX-M, gaps 1-2)
Models / parameters come from the deploy bundle v13.deploy_json (Distance_TTC_v2/results/v13_deploy/deploy.json). Warning levels use
the same min-closing gate, max TTC and hysteresis as ekf_h.
"""

import json
from collections import deque
from pathlib import Path

import numpy as np

from dtt import (
    ttc as T,
)  # Distance_TTC_v2/src (put on sys.path by adas.config.add_import_paths)

FILTERS = ("ls5", "ekf_h", "ekf")


def load_priors(cfg: dict, key: str = "priors_json") -> dict:
    """Detector class -> H (m), via the KITTI prior class named in config."""
    d = json.loads(Path(cfg["range"][key]).read_text(encoding="utf-8"))
    kitti = d.get("priors", d)
    return {det: float(kitti[k]) for det, k in cfg["range"]["class_to_prior"].items()}


RANGE_METHODS = ("v2m", "math", "model")
TTC_METHODS = ("filter", "math", "model")


class RangeTTC:
    def __init__(
        self, cfg: dict, fy: float, cy: float = None, fx: float = None, cx: float = None
    ):
        self.tcfg = cfg["ttc"]
        self.rmethod = cfg["range"].get("method", "v2m")
        self.tmethod = self.tcfg.get("method", "filter")
        assert self.rmethod in RANGE_METHODS, (
            f"range.method must be one of {RANGE_METHODS}"
        )
        assert self.tmethod in TTC_METHODS, f"ttc.method must be one of {TTC_METHODS}"
        self.online_depth = self.online_ttc = None
        if self.rmethod != "v2m" or self.tmethod != "filter":
            from dtt.v13 import online as ON

            assert None not in (fx, cx, cy), (
                "range.method / ttc.method math|model need fx, fy, cx, cy"
            )
            assert (
                not (cfg["range"].get("fusion_gp") or {}).get("enabled")
                or self.rmethod == "v2m"
            ), "range.fusion_gp is part of range.method math; disable it"
            dep = ON.load_deploy(cfg["v13"]["deploy_json"])
            self.cam = dict(fx=float(fx), fy=float(fy), cx=float(cx), cy=float(cy))
            thr = int(cfg["v13"].get("threads", 1))
            if self.rmethod != "v2m":
                self.online_depth = ON.OnlineDepth(
                    dep, self.rmethod, dep["ekf_params"], self.tcfg["fps"], threads=thr
                )
            if self.tmethod != "filter":
                self.online_ttc = ON.OnlineTTC(
                    dep,
                    self.tmethod,
                    dep["ekf_params"],
                    int(dep["ttc"]["min_age"]),
                    threads=thr,
                )
            self.max_age_s = float(cfg["v13"].get("track_max_age_s", 1.0))
        fg = cfg["range"].get("fusion_gp") or {}
        self.fusion = None
        if fg.get("enabled"):
            assert cy is not None, "range.fusion_gp needs the principal point c_y"
            from .range_fusion import GroundFusion

            self.fusion = GroundFusion(cfg, fy, cy)
        self.fy = float(fy)
        self.priors = load_priors(cfg)
        self.cfg_class_to_prior = dict(cfg["range"]["class_to_prior"])
        self.lat_priors = (
            load_priors(cfg, "lateral_priors_json")
            if cfg["range"].get("lateral_priors_json")
            else None
        )
        self.filter = self.tcfg.get("filter", "ekf_h")
        assert self.filter in FILTERS, f"ttc.filter must be one of {FILTERS}"
        self.kf = None
        if (
            self.filter != "ls5" or self.online_ttc is not None
        ):  # levels of the v13 TTC methods use the ekf_h hysteresis
            from dtt import ttc_kf

            self.ttc_kf = ttc_kf
            self.kf = dict(self.tcfg["kf"])
            self.lv_cfg = dict(
                warn_s=self.tcfg["warn_s"],
                critical_s=self.tcfg["critical_s"],
                warn_off_s=self.kf["warn_off_s"],
                critical_off_s=self.kf["critical_off_s"],
                min_hold_s=self.kf["min_hold_s"],
            )
        vt = cfg["range"].get("vehicle_type") or {}
        self.vtype = None
        if vt.get("enabled"):
            from .vehicle_type import VehicleType

            self.vtype = VehicleType(vt)
        self.hist = {}  # track_id -> deque[(frame, h_px)]
        self.state = {}  # track_id -> (ScaleEKF, Hysteresis, last frame)

    def _height(self, o) -> float:
        H = self.priors[o["cls"]]
        if o.get("H_type_m"):
            return o["H_type_m"]
        if o.get("vtype_mix"):
            Ht, p = o["vtype_mix"]
            return float(np.exp(p * np.log(Ht) + (1 - p) * np.log(H)))
        return H

    def _ttc_kf(self, frame, o, z, h_px):
        tid, t = o["track_id"], frame / self.tcfg["fps"]
        st = self.state.get(tid)
        if st is None:
            st = self.state[tid] = [
                self.ttc_kf.ScaleEKF(self.kf),
                self.ttc_kf.Hysteresis(self.lv_cfg),
                frame,
            ]
        st[2] = frame
        x1, y1, x2, y2 = o["box"]
        h_only = (
            self.filter == "ekf_h"
            or o["cls"] in self.ttc_kf.HEIGHT_ONLY_CLASSES
            or o.get("at_border", False)
        )
        out = st[0].step(t, max(x2 - x1, 1.0), h_px, z, h_only)
        r = out["r"] if out["age"] >= self.kf["min_age"] else np.nan
        if not np.isnan(r) and r * z <= self.tcfg["min_closing_mps"]:
            r = 0.0  # not closing fast enough: Safe, same gate as dtt.ttc.ttc_from_scale
        ttc = 1.0 / r if r > 0 and 1.0 / r <= self.tcfg["max_ttc_s"] else np.nan
        return ttc, st[1].step(r, t), (None if np.isnan(r) else float(r))

    def _v13(self, frame, objects, bgr):
        """(z list or None, 1/TTC list or None) of the v13 methods for this frame (None = keep the classic path)."""
        if self.online_depth is None and self.online_ttc is None:
            return None, None
        assert bgr is not None, "range.method / ttc.method math|model need the frame"
        import cv2

        t = frame / self.tcfg["fps"]
        cp = self.cfg_class_to_prior
        for o in objects:
            o["prior_cls"] = cp[o["cls"]]
        H, W = bgr.shape[:2]
        need_rgb = self.rmethod == "model" or self.tmethod == "model"
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if need_rgb else None
        z = r = None
        if self.online_depth is not None:
            z = [
                zz
                for zz, _ in self.online_depth.update(
                    t, objects, dict(self.cam, img_w=W, img_h=H), rgb
                )
            ]
            self.online_depth.prune(t, self.max_age_s)
        if self.online_ttc is not None:
            img = (
                rgb
                if self.tmethod == "model"
                else cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            )
            r = self.online_ttc.update(t, objects, self.fy, img)
            self.online_ttc.prune(t, self.max_age_s)
        return z, r

    def _level_from_rate(self, frame, o, z, r):
        """TTC / level from a v13 rate with the gates and hysteresis of ekf_h (_ttc_kf)."""
        tid, t = o["track_id"], frame / self.tcfg["fps"]
        st = self.state.get(tid)
        if st is None:
            st = self.state[tid] = [None, self.ttc_kf.Hysteresis(self.lv_cfg), frame]
        st[2] = frame
        r = np.nan if r is None else float(r)
        if not np.isnan(r) and r * z <= self.tcfg["min_closing_mps"]:
            r = 0.0
        ttc = 1.0 / r if r > 0 and 1.0 / r <= self.tcfg["max_ttc_s"] else np.nan
        return ttc, st[1].step(r, t), (None if np.isnan(r) else float(r))

    def update(self, frame: int, objects: list, img_h: int = None, bgr=None) -> list:
        """objects: dicts with track_id, cls, box (x1,y1,x2,y2). Adds z_m, ttc_s, level (0/1/2) in place.
        With range.fusion_gp on, z_m becomes FUc after the TTC level is set (the level does not use the fused Z).
        With range.vehicle_type on, bgr (the frame) is needed for the crops."""
        w = self.tcfg["window"]
        if self.vtype is not None:
            assert bgr is not None, "range.vehicle_type needs the frame"
            self.vtype.update(frame, objects, bgr)
        z_v13, r_v13 = self._v13(frame, objects, bgr)
        for i, o in enumerate(objects):
            h_px = max(o["box"][3] - o["box"][1], 1.0)
            z = (
                z_v13[i]
                if z_v13 is not None
                else float(T.z_from_box(self.fy, self._height(o), h_px))
            )
            if r_v13 is not None:
                ttc, lvl, o["ttc_rate"] = self._level_from_rate(frame, o, z, r_v13[i])
            elif self.kf is not None:
                ttc, lvl, o["ttc_rate"] = self._ttc_kf(frame, o, z, h_px)
            else:
                dq = self.hist.setdefault(o["track_id"], deque(maxlen=w))
                dq.append((frame, h_px))
                ttc = np.nan
                if len(dq) == w:
                    fr = np.array([f for f, _ in dq])
                    hs = np.array([h for _, h in dq])
                    _, t = T.ttc_from_scale(fr, hs, np.full(w, z), self.tcfg)
                    ttc = float(t[-1])
                lvl = int(T.warning_level(np.array([ttc]), self.tcfg)[0])
            o["z_m"] = z
            if self.lat_priors is not None:
                o["z_lat_m"] = float(
                    T.z_from_box(self.fy, self.lat_priors[o["cls"]], h_px)
                )
            o["ttc_s"] = None if np.isnan(ttc) else ttc
            o["level"] = int(lvl)
        if self.fusion is not None:
            assert img_h is not None, "range.fusion_gp needs the image height"
            self.fusion.update(objects, img_h)
        alive = {o["track_id"] for o in objects}
        for tid in [
            t for t in self.hist if t not in alive and self.hist[t][-1][0] < frame - w
        ]:
            del self.hist[tid]  # forget tracks unseen for a full window
        gap = int(round(self.kf["max_gap_s"] * self.tcfg["fps"])) + 1 if self.kf else 0
        for tid in [
            t for t, s in self.state.items() if t not in alive and s[2] < frame - gap
        ]:
            del self.state[tid]
        return objects
