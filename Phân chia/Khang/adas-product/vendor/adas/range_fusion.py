# vendored from ADAS_Pipeline_v1@009d7c4:src/adas/range_fusion.py
"""FUc range (Distance_TTC_v2 Chapter VII, protocols/protocol_v6.json): V2-M fused with a self-calibrated ground-plane cue.

Per object: Z_gp = f_y * cam_h / (y2 - c_y); the camera offset = running median of log(Z_gp / Z_V2M) over the usable
detections seen so far (no ground truth); Z = inverse-variance log fusion of Z_V2M and Z_gp * exp(-offset), with the
bias / sigma(Z) of each cue frozen in the protocol. Until `offset_min_n` detections have been seen, Z stays V2-M, and
it also stays V2-M while exp(offset) is outside `offset_ratio_range` (camera badly mounted / tilted, or not a road scene).
The camera height only scales Z_gp, so the offset absorbs an error in it; the pitch / horizon is what the offset cannot fix
beyond a constant (Distance_TTC_v2 v7 analysis). o['fuc_status'] = warmup | fused | offset_rejected.
All maths comes from dtt (geometry.ground_plane_z, fusion.fuse_log); this class only keeps the running offset."""

import json
from collections import deque
from pathlib import Path

import numpy as np

from dtt.fusion import fuse_log
from dtt.geometry import ground_plane_z


class GroundFusion:
    def __init__(self, cfg: dict, fy: float, cy: float):
        f = cfg["range"]["fusion_gp"]
        proto = json.loads(Path(f["protocol_json"]).read_text(encoding="utf-8"))
        assert proto["frozen_methods"]["cand"] == "FUc", "protocol does not freeze FUc"
        g, v6 = proto["config_ground"], proto["config_v6"]
        P = proto["params"]["cue_params"]
        self.p_v2m, self.p_gp = P["v2m"], P["gpc"]
        self.cam_h = float(
            f.get("camera_height_m") or g["camera_height_m"]
        )  # camera of this run (KITTI default)
        self.horizon, self.gp_min = g["horizon_offset_px"], g["gp_min_px"]
        self.edge, self.min_h = v6["gp_bottom_edge_px"], v6["min_det_box_h_px"]
        self.fy, self.cy = float(fy), float(cy)
        self.min_n = int(f["offset_min_n"])
        lo, hi = f.get("offset_ratio_range", [0.0, float("inf")])
        self.log_lo, self.log_hi = np.log(max(lo, 1e-12)), np.log(hi)
        self.logs = deque(maxlen=int(f["offset_window"]))

    def offset(self):
        return float(np.median(self.logs)) if len(self.logs) >= self.min_n else None

    def update(self, objects: list, img_h: int) -> list:
        """Needs o['box'], o['z_m'] (V2-M). Keeps V2-M in o['z_v2m_m'] and replaces o['z_m'] by FUc when available."""
        if not objects:
            return objects
        box = np.array([o["box"] for o in objects], float)
        z_v = np.array([o["z_m"] for o in objects], float)
        z_g = ground_plane_z(
            self.fy, self.cy, box[:, 3], self.cam_h, self.horizon, self.gp_min
        )
        z_g = np.where(box[:, 3] >= img_h - self.edge, np.nan, z_g)
        use = np.isfinite(z_g) & (box[:, 3] - box[:, 1] >= self.min_h)
        self.logs.extend(np.log(z_g[use] / z_v[use]).tolist())
        off = self.offset()
        for o, zv in zip(objects, z_v):
            o["z_v2m_m"] = float(zv)
        status = "warmup" if off is None else ("fused" if self.log_lo <= off <= self.log_hi else "offset_rejected")
        for o in objects:
            o["fuc_status"] = status
        if status != "fused":
            return objects
        z = fuse_log([z_v, z_g * np.exp(-off)], [self.p_v2m, self.p_gp])
        for o, zf in zip(objects, z):
            o["z_m"] = float(zf)
        return objects
