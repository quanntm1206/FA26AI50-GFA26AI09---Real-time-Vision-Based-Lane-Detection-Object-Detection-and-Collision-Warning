"""Distance + TTC + warning per tracked object, online (one frame at a time).

All maths comes from Khang's Distance_TTC_v2 (`dtt.ttc`): Z = f_y * H_eff / h (V2 prior),
TTC by scale change over the last `window` frames (H cancels), levels Safe / Warning / Critical.
This module only keeps the per-track history needed to call those functions online.
"""

import json
from collections import deque
from pathlib import Path

import numpy as np

from dtt import (
    ttc as T,
)  # Distance_TTC_v2/src (put on sys.path by adas.config.add_import_paths)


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
        self.hist = {}  # track_id -> deque[(frame, h_px)]

    def update(self, frame: int, objects: list, img_h: int = None) -> list:
        """objects: dicts with track_id, cls, box (x1,y1,x2,y2). Adds z_m, ttc_s, level (0/1/2) in place.
        With range.fusion_gp on, z_m becomes FUc after the TTC level is set (the level does not use the fused Z)."""
        w = self.tcfg["window"]
        for o in objects:
            h_px = max(o["box"][3] - o["box"][1], 1.0)
            dq = self.hist.setdefault(o["track_id"], deque(maxlen=w))
            dq.append((frame, h_px))
            z = float(T.z_from_box(self.fy, self.priors[o["cls"]], h_px))
            ttc = np.nan
            if len(dq) == w:
                fr = np.array([f for f, _ in dq])
                hs = np.array([h for _, h in dq])
                _, t = T.ttc_from_scale(fr, hs, np.full(w, z), self.tcfg)
                ttc = float(t[-1])
            o["z_m"] = z
            if self.lat_priors is not None:
                o["z_lat_m"] = float(T.z_from_box(self.fy, self.lat_priors[o["cls"]], h_px))
            o["ttc_s"] = None if np.isnan(ttc) else ttc
            o["level"] = int(T.warning_level(np.array([ttc]), self.tcfg)[0])
        if self.fusion is not None:
            assert img_h is not None, "range.fusion_gp needs the image height"
            self.fusion.update(objects, img_h)
        alive = {o["track_id"] for o in objects}
        for tid in [
            t for t in self.hist if t not in alive and self.hist[t][-1][0] < frame - w
        ]:
            del self.hist[tid]  # forget tracks unseen for a full window
        return objects
