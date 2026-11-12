# vendored from ADAS_Pipeline_v1@009d7c4:src/adas/pipeline.py
"""Orchestrator: lane branch and object branch on the same frame (2 threads or sequential), then fusion.

    frame -+-> LaneModule  (CLRNet -> C16 -> lane events)          -+
           +-> Detector    (D1 + ByteTrack, 7 classes)  -> RangeTTC -+-> EgoCorridor -> FCW level

FCW level of a frame = max warning level over objects inside the ego corridor (fcw.policy all_in_path), or the level
of the closest in-corridor object (lead_only). Optional cut-in channel: adas.policies.CutInTracker.
Optional ego speed (adas.ego_speed.EgoSpeed, GPS of a LaneTeach recording): FCW is muted below
ego.speed_gate_kmh and the time headway THW = Z / v of the closest in-corridor object is reported.
"""

import time
from concurrent.futures import ThreadPoolExecutor

from .corridor import EgoCorridor
from .ego_speed import thw_s
from .policies import CutInTracker, lead_only
from .range_ttc import RangeTTC

LEVEL_NAMES = ["Safe", "Warning", "Critical"]


class Pipeline:
    def __init__(self, cfg, detector, lane, fx, fy, cx, parallel=True, ego=None, cy=None):
        self.det, self.lane = detector, lane
        self.ego, self.ego_cfg = ego, cfg.get("ego", {})
        self.range = RangeTTC(cfg, fy, cy)
        self.corr = EgoCorridor(cfg, fx, cx)
        self.use_lane_corridor = (
            cfg["corridor"].get("mode", "fixed") == "lane_then_fixed"
        )
        self.lead_only = cfg.get("fcw", {}).get("policy", "all_in_path") == "lead_only"
        self.cutin = CutInTracker(cfg) if cfg.get("cutin", {}).get("enabled") else None
        self.pool = (
            ThreadPoolExecutor(max_workers=2) if parallel and lane is not None else None
        )
        self.frame = 0
        # E4: lane branch every k-th frame, result reused in between (as the phone app's lane_every)
        self.lane_every = max(1, int(cfg["lane"].get("every", 1)))
        self._last_lane = None

    def _timed(self, fn, *a):
        t = time.perf_counter()
        r = fn(*a)
        return r, (time.perf_counter() - t) * 1000.0

    def process(self, bgr, t_ns: int) -> dict:
        t0 = time.perf_counter()
        run_lane = self.lane is not None and (self.frame % self.lane_every == 0 or self._last_lane is None)
        if self.pool is not None and run_lane:
            fl = self.pool.submit(self._timed, self.lane.step, bgr, t_ns)
            objs, ms_det = self._timed(self.det.step, bgr)
            lane, ms_lane = fl.result()
        else:
            objs, ms_det = self._timed(self.det.step, bgr)
            lane, ms_lane = (
                self._timed(self.lane.step, bgr, t_ns) if run_lane else (self._last_lane, 0.0)
            )
        if run_lane:
            self._last_lane = lane
        t1 = time.perf_counter()
        self.range.update(self.frame, objs, bgr.shape[0], bgr)
        bounds = (
            self.corr.lane_bounds(lane["lanes"], lane["ego_idx"], bgr.shape[0])
            if lane and self.use_lane_corridor
            else None
        )
        rule = self.corr.tag(objs, bounds)
        if self.lead_only:
            lead = lead_only(objs)
            fcw = lead["level"] if lead else 0
        else:
            fcw = max((o["level"] for o in objs if o["in_path"]), default=0)
        if self.cutin is not None:
            self.cutin.update(self.frame, objs)
        cutin_alert = any(o.get("cutin") for o in objs)
        v = thw = None
        muted = False
        if self.ego is not None:
            v = self.ego.at(t_ns / 1e6)
            lead = lead_only(objs)
            thw = thw_s(lead["z_m"] if lead else None, v, float(self.ego_cfg.get("thw_min_speed_mps", 1.0)))
            if v is not None and v * 3.6 < float(self.ego_cfg.get("speed_gate_kmh", 0.0)) and fcw > 0:
                muted, fcw = True, 0
        t2 = time.perf_counter()
        self.frame += 1
        return {
            "frame": self.frame - 1,
            "t_ns": t_ns,
            "objects": objs,
            "lane": lane,
            "corridor_rule": rule,
            "fcw_level": fcw,
            "cutin_alert": cutin_alert,
            "ego_speed_mps": v,
            "thw_s": thw,
            "fcw_muted_low_speed": muted,
            "ms": {
                "detect_track": ms_det,
                "lane": ms_lane,
                "fusion": (t2 - t1) * 1000.0,
                "e2e": (t2 - t0) * 1000.0,
            },
        }

    def close(self):
        if self.pool is not None:
            self.pool.shutdown()
