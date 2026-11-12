# vendored from ADAS_Pipeline_v1@009d7c4:src/adas/range_ttc.py
"""Distance + TTC + warning per tracked object, online (one frame at a time).

All maths comes from Khang's Distance_TTC_v2 (`dtt.ttc`, `dtt.ttc_kf`): Z = f_y * H / h (V2-M prior),
TTC by scale change, levels Safe / Warning / Critical. This module only keeps the per-track state.

ttc.filter (exp/range-v7, Distance_TTC_v2 protocol_v8_ttc_kf.json):
  ls5    least-squares slope of ln h over the last `window` frames (E1)
  ekf_h  (default) EKF on [ln h, 1/TTC], height-only measurement, NIS gate, warning hysteresis (v8 result: TTC jitter -48 %,
         MiD not different from ls5 on the eval sequences)
  ekf    same with (ln w + ln h)/2 (rejected in v8: box width also changes with yaw -> biased TTC)
range.vehicle_type.enabled: per-track body type (adas.vehicle_type) -> per-type height instead of the class prior.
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


class RangeTTC:
    def __init__(self, cfg: dict, fy: float, cy: float = None):
        self.tcfg = cfg["ttc"]
        fg = cfg["range"].get("fusion_gp") or {}
        self.fusion = None
        if fg.get("enabled"):
            assert cy is not None, "range.fusion_gp needs the principal point c_y"
            from .range_fusion import GroundFusion

            self.fusion = GroundFusion(cfg, fy, cy)
        self.fy = float(fy)
        self.priors = load_priors(cfg)
        self.lat_priors = (
            load_priors(cfg, "lateral_priors_json")
            if cfg["range"].get("lateral_priors_json")
            else None
        )
        self.filter = self.tcfg.get("filter", "ekf_h")
        assert self.filter in FILTERS, f"ttc.filter must be one of {FILTERS}"
        self.kf = None
        if self.filter != "ls5":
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

    def update(self, frame: int, objects: list, img_h: int = None, bgr=None) -> list:
        """objects: dicts with track_id, cls, box (x1,y1,x2,y2). Adds z_m, ttc_s, level (0/1/2) in place.
        With range.fusion_gp on, z_m becomes FUc after the TTC level is set (the level does not use the fused Z).
        With range.vehicle_type on, bgr (the frame) is needed for the crops."""
        w = self.tcfg["window"]
        if self.vtype is not None:
            assert bgr is not None, "range.vehicle_type needs the frame"
            self.vtype.update(frame, objects, bgr)
        for o in objects:
            h_px = max(o["box"][3] - o["box"][1], 1.0)
            z = float(T.z_from_box(self.fy, self._height(o), h_px))
            if self.kf is not None:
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
