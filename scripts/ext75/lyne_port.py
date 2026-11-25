"""amendment 75 tier A: Python port of the Lyne-ADAS (Sherin-SEF-AI, MIT, commit 09da6dc) collision-warning fusion. Nothing of Lyne is imported.

Source read only at F:/ext75/Lyne-ADAS/app/src/main/java/com/lyne/adas/l1, cited as LY:<file>:
  detector  inference/ObjectDetector.kt: YOLOv8n Indian-roads (models/weights/lyne-indian-yolov8n.pt), the frame squashed to a 320x320 square
            (camera/FrameConverter "rotate+squash to square"), score >= 0.40 * 0.65 = 0.26, vehicles NMS'd as one group else class-wise
            (IoU 0.5), then RiderMerge; inference/LabelMap.kt: person -> PEDESTRIAN, rider / motorcycle -> MOTORCYCLE, autorickshaw ->
            AUTORICKSHAW, animal not used here
  tracker   fusion/ObjectTracker.kt (greedy IoU / centre matching, class-compatible, smoothing 0.55, 3 hits to confirm, misses 6 / 2)
  range     fusion/RangeEstimator.kt (ground plane + width prior fused in inverse depth), fusion/RangeKalman.kt (CV Kalman on q = 1/d),
            Track.learnWidth, calibration/CameraGeometry.kt (FOV from the dataset intrinsics, pitch from the horizon row, roll 0)
  TTC       fusion/ScaleRateEstimator.kt (recency-weighted LS on ln scale) fused with the Kalman looming rate (FusionEngine.fusedTtc)
  alerts    FusionEngine.update: lead = nearest confirmed vehicle in the metric corridor (EGO_HALF 0.95 m, overlap >= min(0.35, half),
            sticky lead), adaptive TTC thresholds (2.7 / 1.5 s, +0.6 / +0.3 above 80 km/h, +0.3 / +0.15 above 50 km/h), FCW off below
            2.8 m/s, plausibility closing <= v + 3, passing test, CRITICAL needs distance confidence >= 0.40, z >= 3, closing >= 2;
            VRU severity (fusion/PathIntrusion.vruSeverity) for pedestrians / two-wheelers; fusion/AlertGate.kt (FCW 300 / 200 ms, VRU
            220 / 150 ms evidence, release 600 / 700 ms)
NOT PORTED (disclosed): brake-light cue (pixels), low-light estimator (daylight data), height auto-calibration (the calibrated height is given,
as in Lyne's videoTestMode), headway / animal / LDW / sign alerts. Output level = max(FCW, VRU) gate: CAUTION -> 1, CRITICAL -> 2.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

NONE, INFO, CAUTION, CRITICAL = 0, 1, 2, 3          # LY Severity ordinals (INFO counts as NONE in the gate)
VEH = {"CAR", "TRUCK", "BUS", "AUTORICKSHAW"}
VRU = {"PEDESTRIAN", "BICYCLE", "MOTORCYCLE"}
LABEL = {"person": "PEDESTRIAN", "pedestrian": "PEDESTRIAN", "bicycle": "BICYCLE", "car": "CAR", "motorcycle": "MOTORCYCLE",
         "rider": "MOTORCYCLE", "bus": "BUS", "truck": "TRUCK", "autorickshaw": "AUTORICKSHAW"}
WIDTH = {"CAR": 1.80, "TRUCK": 2.40, "BUS": 2.55, "AUTORICKSHAW": 1.40, "MOTORCYCLE": 0.75, "BICYCLE": 0.60, "PEDESTRIAN": 0.50}
WIDTH_REL = {"CAR": 0.09, "TRUCK": 0.14, "BUS": 0.06, "AUTORICKSHAW": 0.10, "MOTORCYCLE": 0.25, "BICYCLE": 0.25, "PEDESTRIAN": 0.30}
TO_APP = {"CAR": "car", "TRUCK": "truck", "BUS": "bus", "AUTORICKSHAW": "car", "MOTORCYCLE": "motorcycle", "BICYCLE": "bicycle",
          "PEDESTRIAN": "pedestrian"}
EDGE_NOISE_PX, BOUNCE_RAD, HEIGHT_REL_SIGMA = 1.3, 0.0045, 0.05
MIN_DEPRESSION_RAD = 0.007
INPUT_PX = 320


# ---------------------------------------------------------------- geometry (LY calibration/CameraGeometry.kt)
@dataclass
class Geom:
    h_fov_deg: float
    v_fov_deg: float
    cam_h: float
    pitch: float
    pitch_sigma: float = 0.015

    def __post_init__(self):
        self.th = math.tan(math.radians(self.h_fov_deg / 2))
        self.tv = math.tan(math.radians(self.v_fov_deg / 2))

    @staticmethod
    def from_intrinsics(fx: float, fy: float, w: int, h: int, horizon_row: float, cam_h: float) -> "Geom":
        hf = 2 * math.degrees(math.atan(w / 2 / fx))
        vf = 2 * math.degrees(math.atan(h / 2 / fy))
        pitch = math.atan((h / 2 - horizon_row) / fy)          # horizon above the centre = pitched down (positive)
        return Geom(hf, vf, cam_h, pitch)

    def u(self, nx): return (nx - 0.5) * 2 * self.th
    def v(self, ny): return (ny - 0.5) * 2 * self.tv
    def depression(self, nx, ny): return self.pitch + math.atan(self.v(ny))
    def lateral(self, nx, d): return self.u(nx) * d
    def implied_width(self, wn, d): return wn * 2 * self.th * d
    def pixel_angle_v(self, px): return 2 * self.tv / max(px, 1)


@dataclass
class Box:
    l: float
    t: float
    r: float
    b: float

    @property
    def w(self): return max(self.r - self.l, 0.0)
    @property
    def h(self): return max(self.b - self.t, 0.0)
    @property
    def cx(self): return (self.l + self.r) / 2
    @property
    def cy(self): return (self.t + self.b) / 2

    def iou(self, o: "Box") -> float:
        ix = max(min(self.r, o.r) - max(self.l, o.l), 0.0)
        iy = max(min(self.b, o.b) - max(self.t, o.t), 0.0)
        inter = ix * iy
        u = self.w * self.h + o.w * o.h - inter
        return inter / u if u > 0 else 0.0


# ---------------------------------------------------------------- range (LY fusion/RangeEstimator.kt, RangeKalman.kt)
@dataclass
class Meas:
    inv: float = math.nan
    inv_sigma: float = math.nan
    inv_jitter: float = math.nan
    width_inv: float = math.nan
    width_sigma: float = math.nan
    ground_inv: float = math.nan
    ground_sigma: float = math.nan

    @property
    def ground_m(self): return 1 / self.ground_inv if self.ground_inv > 0 else math.nan
    @property
    def width_m(self): return 1 / self.width_inv if self.width_inv > 0 else math.nan
    @property
    def ground_rel(self): return self.ground_sigma / self.ground_inv if self.ground_inv > 0 else math.nan


def measure(cls: str, b: Box, g: Geom, learned_w: float, learned_rel: float, edge_px: float = EDGE_NOISE_PX) -> Meas | None:
    m = Meas()
    px = max(INPUT_PX, 96)
    wj = gj = 0.0
    if not (b.l <= 0.004 or b.r >= 0.996) and b.w > 0.003:
        real_w = learned_w if not math.isnan(learned_w) else WIDTH[cls]
        rel = learned_rel if not math.isnan(learned_w) else WIDTH_REL[cls]
        k = 2 * g.th / real_w
        q = b.w * k
        jit = (edge_px * 1.414 / px) * k
        m.width_inv, m.width_sigma, wj = q, math.hypot(jit, q * rel), jit
    if b.b < 0.992:
        a = g.depression(b.cx, b.b)
        if a >= MIN_DEPRESSION_RAD * 0.5:
            q = math.tan(a) / g.cam_h
            dqda = 1 / (g.cam_h * math.cos(a) ** 2)
            jit = dqda * math.hypot(BOUNCE_RAD, g.pixel_angle_v(INPUT_PX) * edge_px)
            m.ground_inv = q
            m.ground_sigma = math.sqrt(jit ** 2 + (dqda * g.pitch_sigma) ** 2 + (q * HEIGHT_REL_SIGMA) ** 2)
            gj = jit
    hw, hg = not math.isnan(m.width_inv), not math.isnan(m.ground_inv)
    if hw and hg:
        ww, wg = 1 / m.width_sigma ** 2, 1 / m.ground_sigma ** 2
        fw, fg = ww / (ww + wg), wg / (ww + wg)
        q = fw * m.width_inv + fg * m.ground_inv
        s = math.sqrt(1 / (ww + wg))
        gap, comb = abs(m.width_inv - m.ground_inv), math.sqrt(1 / ww + 1 / wg)
        if gap > 3 * comb:
            s = max(s, gap * 0.5)
        m.inv, m.inv_sigma, m.inv_jitter = q, s, math.sqrt((fw * wj) ** 2 + (fg * gj) ** 2)
    elif hw:
        m.inv, m.inv_sigma, m.inv_jitter = m.width_inv, m.width_sigma, wj
    elif hg:
        m.inv, m.inv_sigma, m.inv_jitter = m.ground_inv, m.ground_sigma, gj
    else:
        return None
    m.inv = min(max(m.inv, 1 / 200), 1 / 0.8)
    return m


class RangeKalman:
    GATE_CHI2, MIN_Q = 16.0, 1 / 250

    def __init__(self, accel_sigma: float = 7.0):
        self.a = accel_sigma
        self.reset()

    def reset(self):
        self.q, self.qd, self.p00, self.p01, self.p11, self.out_run, self.updates = math.nan, 0.0, 0.0, 0.0, 0.0, 0, 0

    @property
    def ok(self): return not math.isnan(self.q)
    @property
    def d(self): return 1 / self.q if self.ok and self.q > 0 else math.nan
    @property
    def v(self): return -self.qd / self.q ** 2 if self.ok and self.q > 0 else 0.0
    @property
    def sigma_q(self): return math.sqrt(max(self.p00, 0.0))

    def predict(self, dt: float):
        if not self.ok or dt <= 0:
            return
        t = min(dt, 1.0)
        self.q += self.qd * t
        if self.q < self.MIN_Q:
            self.q = self.MIN_Q
            self.qd = max(self.qd, 0.0)
        sa = self.a * self.q ** 2 + 2 * self.qd ** 2 / max(self.q, self.MIN_Q) * 0.5
        qn = sa * sa
        self.p00, self.p01, self.p11 = (self.p00 + 2 * t * self.p01 + t * t * self.p11 + qn * t ** 4 / 4,
                                        self.p01 + t * self.p11 + qn * t ** 3 / 2, self.p11 + qn * t * t)

    def update(self, z: float, sigma: float) -> bool:
        r = max(sigma * sigma, 1e-8)
        if not self.ok:
            self.q, self.qd, self.p00, self.p11, self.p01, self.updates = z, 0.0, r, (12 * z * z) ** 2, 0.0, 1
            return True
        y = z - self.q
        s = self.p00 + r
        if y * y / s > self.GATE_CHI2:
            self.out_run += 1
            if self.out_run >= 4:
                self.reset()
                self.update(z, sigma)
                return True
            return False
        self.out_run = 0
        k0, k1 = self.p00 / s, self.p01 / s
        self.q += k0 * y
        self.qd += k1 * y
        self.p00, self.p01, self.p11 = (1 - k0) * self.p00, (1 - k0) * self.p01, self.p11 - k1 * self.p01
        self.q = max(self.q, self.MIN_Q)
        self.updates += 1
        return True

    def loom(self): return self.qd / self.q if self.ok and self.q > 0 else math.nan

    def loom_sigma(self):
        return math.sqrt(self.p11 + (self.qd / self.q) ** 2 * self.p00) / self.q if self.ok and self.q > 0 else math.nan


class ScaleRate:
    """LY fusion/ScaleRateEstimator.kt (capacity 24, window 1.2 s, half-life 0.35 s)."""
    DECAY = 0.6931 / 0.35

    def __init__(self, cap: int = 24, window: float = 1.2):
        self.cap, self.window = cap, window
        self.reset()

    def reset(self):
        self.ts, self.ys, self.rate, self.sigma = [], [], math.nan, math.nan

    def add(self, t: float, scale: float):
        if scale <= 1e-4:
            return
        self.ts.append(t)
        self.ys.append(math.log(scale))
        self.ts, self.ys = self.ts[-self.cap:], self.ys[-self.cap:]
        self._fit(t)

    def _fit(self, now: float):
        idx = [i for i in range(len(self.ts)) if now - self.ts[i] <= self.window]
        if len(idx) < 5 or now - min(self.ts[i] for i in idx) < 0.3:
            self.rate = self.sigma = math.nan
            return
        w = np.array([math.exp(-(now - self.ts[i]) * self.DECAY) for i in idx])
        t = np.array([self.ts[i] for i in idx])
        y = np.array([self.ys[i] for i in idx])
        sw = w.sum()
        mt, my = (w * t).sum() / sw, (w * y).sum() / sw
        stt = (w * (t - mt) ** 2).sum()
        if stt < 1e-9:
            self.rate = self.sigma = math.nan
            return
        slope = (w * (t - mt) * (y - my)).sum() / stt
        ssr = (w * (y - (my + slope * (t - mt))) ** 2).sum()
        n_eff = sw * sw / (w * w).sum()
        res_var = max(ssr / sw * n_eff / max(n_eff - 2, 1.0), 0.0004)
        self.rate = float(slope)
        self.sigma = float(math.sqrt(res_var / (stt / sw) / max(n_eff - 2, 1.0)))


# ---------------------------------------------------------------- tracker (LY fusion/ObjectTracker.kt)
class Track:
    SMOOTH, STALE_S = 0.55, 0.8

    def __init__(self, tid: int, cls: str, box: Box, score: float, now: float):
        self.id, self.box, self.raw, self.score = tid, box, box, score
        self.hits, self.misses, self.first, self.last_match, self.last_step = 1, 0, now, now, 0.0
        self.votes = {cls: 3}
        self.cls = cls
        self.kf, self.sr, self.meas = RangeKalman(), ScaleRate(), Meas()
        self.wsum = self.wweight = 0.0
        self.learned_w, self.learned_rel = math.nan, 1.0
        self.lateral, self.in_path, self.vx, self.vy, self.vs = math.nan, False, 0.0, 0.0, 0.0
        self.bias_inv_sigma, self.last_meas = 0.0, now

    confirmed = property(lambda s: s.hits >= 3)
    distance = property(lambda s: s.kf.d)
    closing = property(lambda s: -s.kf.v)

    def age(self, now): return now - self.first

    def predicted(self, now: float) -> Box:
        dt = min(max(now - self.last_match, 0.0), 0.5)
        if dt == 0 or self.hits < 2:
            return self.box
        cx, cy, k = self.box.cx + self.vx * dt, self.box.cy + self.vy * dt, math.exp(self.vs * dt)
        hw, hh = self.box.w * k / 2, self.box.h * k / 2
        return Box(cx - hw, cy - hh, cx + hw, cy + hh)

    def matched(self, cls: str, b: Box, score: float, now: float):
        dtm = now - self.last_match
        if 0.01 <= dtm <= 0.6:
            self.vx += 0.5 * ((b.cx - self.box.cx) / dtm - self.vx)
            self.vy += 0.5 * ((b.cy - self.box.cy) / dtm - self.vy)
            self.vs += 0.5 * (math.log(max(b.w, 1e-3) / max(self.box.w, 1e-3)) / dtm - self.vs)
            self.vx, self.vy, self.vs = min(max(self.vx, -2), 2), min(max(self.vy, -1), 1), min(max(self.vs, -3), 3)
        self.raw = b
        a = self.SMOOTH
        o = self.box
        self.box = Box(o.l + a * (b.l - o.l), o.t + a * (b.t - o.t), o.r + a * (b.r - o.r), o.b + a * (b.b - o.b))
        self.score = 0.6 * self.score + 0.4 * score
        self.hits += 1
        self.misses = 0
        self.last_match = now
        self.votes[cls] = self.votes.get(cls, 0) + 1
        self.cls = max(self.votes, key=lambda c: self.votes[c])

    def step(self, now: float, fresh: bool, g: Geom):
        dt = 0.0 if self.last_step == 0 else now - self.last_step
        self.last_step = now
        self.kf.predict(dt)
        if self.kf.ok and now - self.last_meas > self.STALE_S:
            self.kf.reset()
            self.sr.reset()
        if not fresh:
            return
        b = self.raw
        if b.l <= 0.004 or b.r >= 0.996 or b.b >= 0.992:
            self.sr.reset()
        else:
            self.sr.add(now, math.sqrt(b.w * b.h))
        m = measure(self.cls, b, g, self.learned_w, self.learned_rel)
        if m is not None:
            self.meas = m
            self.kf.update(m.inv, max(m.inv_jitter, 0.01 * m.inv))
            self.last_meas = now
            self.bias_inv_sigma = math.sqrt(max(m.inv_sigma ** 2 - m.inv_jitter ** 2, 0.0))
            self._learn_width(g)

    def _learn_width(self, g: Geom):
        m = self.meas
        gd = m.ground_m
        if math.isnan(gd) or math.isnan(m.width_m) or gd > 35 or m.ground_rel > 0.10:
            return
        implied, prior = g.implied_width(self.raw.w, gd), WIDTH[self.cls]
        if implied < prior * 0.65 or implied > prior * 1.5:
            return
        quant = 1.84 / max(self.raw.w * INPUT_PX, 1.0)
        w = 1.0 / (m.ground_rel ** 2 + quant ** 2)
        self.wsum += implied * w
        self.wweight += w
        if self.wweight > 4000:
            self.wsum *= 0.5
            self.wweight *= 0.5
        rel = max(0.045, 1.0 / math.sqrt(self.wweight))
        if rel < WIDTH_REL[self.cls]:
            self.learned_w, self.learned_rel = self.wsum / self.wweight, rel

    @property
    def sigma_m(self):
        q = self.kf.q
        if math.isnan(q) or q <= 0:
            return math.nan
        return math.hypot(self.kf.sigma_q, self.bias_inv_sigma) / (q * q)


def compatible(a: str, b: str) -> bool:
    return a == b or (a in VEH and b in VEH) or {a, b} == {"MOTORCYCLE", "BICYCLE"}


class Tracker:
    def __init__(self, min_iou: float = 0.2, max_misses: int = 6):
        self.tracks: list[Track] = []
        self.next_id, self.min_iou, self.max_misses = 1, min_iou, max_misses

    def _score(self, t: Box, d: Box) -> float:
        iou = t.iou(d)
        if iou >= self.min_iou:
            return 0.2 + iou
        maxw = max(t.w, d.w, 1e-3)
        dist = math.hypot(t.cx - d.cx, t.cy - d.cy)
        ratio = d.w / max(t.w, 1e-4)
        if dist < 0.9 * maxw and 0.6 <= ratio <= 1.65 and abs(t.cy - d.cy) < 0.7 * max(t.h, d.h):
            return 0.2 * (1 - dist / (0.9 * maxw))
        return 0.0

    def update(self, dets: list[tuple[str, Box, float]], spawn: float, now: float) -> list[Track]:
        mt, md = [False] * len(self.tracks), [False] * len(dets)
        for i, (_, b, _) in enumerate(dets):
            if b.b >= 0.95 and b.t >= 0.78:                 # ego artifact
                md[i] = True
        while True:
            best, bt, bd = 0.05, -1, -1
            for ti, t in enumerate(self.tracks):
                if mt[ti]:
                    continue
                pb = t.predicted(now)
                for di, (c, b, _) in enumerate(dets):
                    if md[di] or not compatible(t.cls, c):
                        continue
                    s = self._score(pb, b)
                    if s > best:
                        best, bt, bd = s, ti, di
            if bt < 0:
                break
            c, b, sc = dets[bd]
            self.tracks[bt].matched(c, b, sc, now)
            mt[bt] = md[bd] = True
        for i in range(len(self.tracks) - 1, -1, -1):
            if not mt[i]:
                t = self.tracks[i]
                t.misses += 1
                if t.misses > (self.max_misses if t.confirmed else 2):
                    self.tracks.pop(i)
        changed = True
        while changed:
            changed = False
            for i in range(len(self.tracks)):
                for j in range(i + 1, len(self.tracks)):
                    ti, tj = self.tracks[i], self.tracks[j]
                    if compatible(ti.cls, tj.cls) and ti.box.iou(tj.box) >= 0.55:
                        self.tracks.pop(j if ti.hits >= tj.hits else i)
                        changed = True
                        break
                if changed:
                    break
        for i, (c, b, sc) in enumerate(dets):
            if not md[i] and sc >= spawn and len(self.tracks) < 48:
                self.tracks.append(Track(self.next_id, c, b, sc, now))
                self.next_id += 1
        return self.tracks


# ---------------------------------------------------------------- alerts (LY fusion/AlertGate.kt, PathIntrusion.kt)
class AlertGate:
    def __init__(self, caution_on: float, critical_on: float, off: float = 0.7, rearm: float = 4.0):
        self.c_on, self.k_on, self.off, self.rearm = caution_on, critical_on, off, rearm
        self.active, self.ev_c, self.ev_k, self.last, self.below = NONE, 0.0, 0.0, -1.0, 0.0

    def update(self, raw: int, now: float) -> int:
        r = NONE if raw == INFO else raw
        dt = 0.0 if self.last < 0 else min(max(now - self.last, 0.0), 0.5)
        self.last = now
        acc = lambda ev, on, hold: min(ev + dt, hold * 1.5) if on else max(ev - dt * 0.5, 0.0)   # noqa: E731
        self.ev_c = acc(self.ev_c, r >= CAUTION, self.c_on)
        self.ev_k = acc(self.ev_k, r == CRITICAL, self.k_on)
        crit_need = self.k_on / 2 if self.active == CAUTION else self.k_on
        target = CRITICAL if (self.ev_k >= crit_need and self.ev_k > 0) else CAUTION if (self.ev_c >= self.c_on and self.ev_c > 0) else NONE
        nxt = self.active
        if target > self.active:
            nxt, self.below = target, 0.0
        elif r < self.active:
            if self.below == 0.0:
                self.below = now if now != 0.0 else 1e-9
            if now - self.below >= self.off:
                nxt = r
                if r < CRITICAL:
                    self.ev_k = 0.0
                if r < CAUTION:
                    self.ev_c = 0.0
                self.below = 0.0
        else:
            self.below = 0.0
        self.active = nxt
        return self.active

    def reset_evidence(self):
        self.ev_c = self.ev_k = 0.0


def path_center(d: float, v: float, yaw: float) -> float:
    if math.isnan(v) or v < 3 or abs(yaw) < 0.02:
        return 0.0
    k = min(max(yaw / v, -0.1), 0.1)
    return min(max(-k * d * d / 2, -6), 6)


def overlap(lat: float, half: float, center: float, half_c: float) -> float:
    return min(lat + half, center + half_c) - max(lat - half, center - half_c)


def vru_severity(d, v_ego, closing, in_ego, in_wide, rider) -> int:
    if not in_wide or math.isnan(d):
        return NONE
    v = 6.0 if math.isnan(v_ego) else v_ego
    if v < 1.5:
        return INFO if d < 12 else NONE
    if math.isnan(closing):
        if in_ego and (d < 12 or d / v < 3.0):
            return CAUTION
        return INFO if d < 25 else NONE
    if closing < max(1.0, 0.35 * v) or closing > v + 3:
        return INFO if d < 25 else NONE
    ttr = d / max(closing, v - 2.5)
    if not math.isnan(v_ego) and v < 4.2:
        if in_ego and ttr < 1.2 and closing >= 1.0:
            return CAUTION if rider else CRITICAL
        if in_ego and ttr < 2.0:
            return CAUTION
        return INFO if d < 25 else NONE
    if in_ego and (ttr < 1.6 or d < 4):
        return CAUTION if math.isnan(v_ego) else CRITICAL
    if (in_ego and ttr < 3.0) or ttr < 1.8:
        return CAUTION
    return INFO if d < 25 else NONE


# ---------------------------------------------------------------- engine (LY fusion/FusionEngine.kt, FCW + VRU)
@dataclass
class Ttc:
    valid: bool
    ttc: float = math.nan
    lam: float = 0.0
    z: float = 0.0


def fused_ttc(t: Track, min_z: float = 2.0) -> Ttc:
    ws = ls = 0.0
    single = single_z = 0.0
    if not math.isnan(t.sr.rate) and t.sr.sigma > 0:
        w = 1 / t.sr.sigma ** 2
        ws += w
        ls += w * t.sr.rate
        zz = t.sr.rate / t.sr.sigma
        if zz >= 2.5 and t.sr.rate > single:
            single, single_z = t.sr.rate, zz
    if t.kf.updates >= 4:
        lr, s = t.kf.loom(), t.kf.loom_sigma()
        if not math.isnan(lr) and s > 0:
            w = 1 / s ** 2
            ws += w
            ls += w * lr
            zz = lr / s
            if zz >= 2.5 and lr > single:
                single, single_z = lr, zz
    if ws <= 0:
        return Ttc(False)
    lam = ls / ws
    z = lam / math.sqrt(1 / ws)
    if single > lam:
        lam, z = single, single_z
    if lam <= 0.02 or z < min_z:
        return Ttc(False)
    return Ttc(True, min(max(1 / lam, 0.0), 30.0), lam, z)


def edge_lateral(b: Box, d: float, half: float, g: Geom) -> float:
    c = g.lateral(b.cx, d)
    if b.l <= 0.01 and b.r < 0.99:
        return min(c, g.lateral(b.r, d) - half)
    if b.r >= 0.99 and b.l > 0.01:
        return max(c, g.lateral(b.l, d) + half)
    return c


def lateral_velocity(t: Track, d: float, closing_fb: float, g: Geom) -> float:
    if t.hits < 2:
        return 0.0
    u = g.lateral(t.box.cx, 1.0)
    dud = g.lateral(t.box.cx + t.vx, d) - g.lateral(t.box.cx, d)
    ce = t.closing if (t.kf.updates >= 3 and not math.isnan(t.closing)) else closing_fb
    return min(max(dud - u * ce, -4.0), 4.0)


class LyneEngine:
    def __init__(self, g: Geom):
        self.g = g
        self.tracker = Tracker()
        self.fcw = AlertGate(0.300, 0.200, off=0.6)
        self.vru = AlertGate(0.220, 0.150)
        self.lead_id = -1
        self.last_lead_box: Box | None = None

    def update(self, dets: list[tuple[str, Box, float]], now: float, v: float) -> tuple[int, Track | None]:
        g = self.g
        tracks = self.tracker.update(dets, 0.40, now)
        for t in tracks:
            t.step(now, t.misses == 0, g)
            d = t.distance
            if math.isnan(d):
                t.in_path, t.lateral = False, math.nan
                continue
            half = (WIDTH[t.cls] if math.isnan(t.learned_w) else t.learned_w) / 2
            t.lateral = edge_lateral(t.box, d, half, g)
            ov = overlap(t.lateral, half, path_center(d, v, 0.0), 0.95)
            t.in_path = ov >= min(0.35, half) or (t.id == self.lead_id and ov > 0.05)
        kmh = v * 3.6 if not math.isnan(v) else math.nan
        ttc_c, ttc_k = 2.7, 1.5
        if not math.isnan(kmh):
            add = 0.6 if kmh > 80 else 0.3 if kmh > 50 else 0.0
            ttc_c += add
            ttc_k += add * 0.5
        lead = None
        for t in tracks:
            if t.cls not in VEH or not t.confirmed or not t.in_path or t.misses > 2 or math.isnan(t.distance):
                continue
            if lead is None or t.distance < lead.distance:
                lead = t
        prev = next((t for t in tracks if t.id == self.lead_id and t.in_path and t.misses <= 2 and not math.isnan(t.distance)), None)
        if prev is not None and lead is not None and prev is not lead and lead.distance > prev.distance - 3:
            lead = prev
        nid = lead.id if lead else -1
        if nid != self.lead_id:
            same = lead is not None and self.last_lead_box is not None and lead.box.iou(self.last_lead_box) > 0.3
            if not same:
                self.fcw.reset_evidence()
        self.lead_id, self.last_lead_box = nid, (lead.box if lead else None)
        fcw_raw = NONE
        if lead is not None:
            d, sd = lead.distance, lead.sigma_m
            rel = sd / max(d, 0.5)
            conf = min(max(min(max(1 - (rel - 0.05) / 0.35, 0.0), 1.0) * (0.6 + 0.4 * lead.score), 0.0), 1.0)
            ttc = fused_ttc(lead, 2.0)
            known = not math.isnan(v)
            moving = not known or v >= 2.8
            if ttc.valid:
                closing = ttc.lam * d
                plausible = not known or closing <= v + 3
                vlat = lateral_velocity(lead, d, v if known else closing, g)
                center = path_center(d, v, 0.0)
                lat_c = lead.lateral + vlat * min(max(ttc.ttc, 0.0), 3.0)
                half = (WIDTH[lead.cls] if math.isnan(lead.learned_w) else lead.learned_w) / 2
                off = lead.lateral - center
                passing = abs(off) > 0.8 and vlat * off > 0 and abs(vlat) >= 0.5 and overlap(lat_c, half, center, 0.95) <= 0
                if plausible and moving and not passing:
                    mature = lead.age(now) >= 0.5 and lead.hits >= 4 and lead.misses <= 1
                    if mature and closing >= 1:
                        hard = conf >= 0.40 and ttc.z >= 3 and closing >= 2
                        fcw_raw = (CRITICAL if hard else CAUTION) if ttc.ttc < ttc_k else CAUTION if ttc.ttc < ttc_c else NONE
        vru_raw, vru_track = NONE, None
        for t in tracks:
            if t.cls not in VRU or t.misses > 1:
                continue
            d = t.distance
            if math.isnan(d) or math.isnan(t.lateral):
                continue
            if not t.confirmed and not (t.hits >= 2 and d < 15):
                continue
            center = path_center(d, v, 0.0)
            half = WIDTH[t.cls] / 2
            ve = 6.0 if math.isnan(v) else v
            vlat = lateral_velocity(t, d, ve, g)
            treach = min(max(d / max(ve, 1.5), 0.0), 2.0)
            lp = t.lateral + vlat * treach
            moving_in = abs(lp - center) < abs(t.lateral - center) - 0.2
            pred_in = moving_in and overlap(lp, half, center, 0.95 + 0.3) > 0
            in_ego = pred_in or overlap(t.lateral, half, center, 0.95 + 0.3) > 0
            in_wide = pred_in or overlap(t.lateral, half, center, 0.95 + 1.5) > 0
            ft = fused_ttc(t)
            closing = ft.lam * d if ft.valid else (t.closing if t.kf.updates >= 4 else math.nan)
            s = vru_severity(d, v, closing, in_ego, in_wide, t.cls != "PEDESTRIAN")
            if s > vru_raw:
                vru_raw, vru_track = s, t
        a_f = self.fcw.update(fcw_raw, now)
        a_v = self.vru.update(vru_raw, now)
        lv = {NONE: 0, CAUTION: 1, CRITICAL: 2}
        level = max(lv.get(a_f, 0), lv.get(a_v, 0))
        out = lead if lv.get(a_f, 0) >= lv.get(a_v, 0) else vru_track
        return level, (out if out is not None else lead or vru_track)


# ---------------------------------------------------------------- detector + system for scripts/ext75/run_tiera.py
def rider_merge(dets: list[tuple[str, Box, float]]) -> list[tuple[str, Box, float]]:
    """LY inference/RiderMerge.kt (SEAT_FRAC 0.70)."""
    tw_idx = [j for j, d in enumerate(dets) if d[0] in ("MOTORCYCLE", "BICYCLE")]
    if not tw_idx or not any(d[0] == "PEDESTRIAN" for d in dets):
        return dets
    target = {}
    for i, (c, p, _) in enumerate(dets):
        if c != "PEDESTRIAN":
            continue
        best, best_ov = -1, 0.0
        for j in tw_idx:
            tw = dets[j][1]
            if tw.h <= 0 or tw.w <= 0 or not (tw.l <= p.cx <= tw.r) or not (tw.t <= p.b <= tw.t + 0.70 * tw.h):
                continue
            if p.h < 0.4 * tw.h or p.w > 1.6 * tw.w:
                continue
            ov = max(min(p.r, tw.r) - max(p.l, tw.l), 0.0)
            if best < 0 or ov > best_ov:
                best, best_ov = j, ov
        if best >= 0:
            target[i] = best
    out = list(dets)
    for i, j in target.items():
        c, tw, s = out[j]
        if dets[i][1].t < tw.t:
            out[j] = (c, Box(tw.l, dets[i][1].t, tw.r, tw.b), s)
    return [d for k, d in enumerate(out) if k not in target]


def group_nms(dets: list[tuple[str, Box, float]], iou: float = 0.5) -> list[tuple[str, Box, float]]:
    """LY ObjectDetector.nms: vehicles as one group, other classes class-wise, by score."""
    grp = lambda c: "VEH" if c in VEH else c      # noqa: E731
    dets = sorted(dets, key=lambda d: -d[2])
    keep, removed = [], [False] * len(dets)
    for i, a in enumerate(dets):
        if removed[i]:
            continue
        keep.append(a)
        for j in range(i + 1, len(dets)):
            if not removed[j] and grp(a[0]) == grp(dets[j][0]) and a[1].iou(dets[j][1]) > iou:
                removed[j] = True
    return keep


class LyneSystem:
    def __init__(self, weights: str):
        from ultralytics import YOLO
        self.det = YOLO(weights)
        self.eng = None

    def reset(self, dataset: str, seq: str, calib: dict) -> None:
        self.eng = LyneEngine(Geom.from_intrinsics(calib["fy"], calib["fy"], int(calib["w"]), int(calib["h"]), calib["cy"], calib["cam_h"]))

    def detect(self, frame) -> list[tuple[str, Box, float]]:
        sq = cv2.resize(frame, (INPUT_PX, INPUT_PX))           # squash to square (no letterbox)
        r = self.det.predict(sq, imgsz=INPUT_PX, conf=0.26, iou=0.99, agnostic_nms=False, verbose=False)[0]
        dets = []
        for b, c, k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()):
            cls = LABEL.get(self.det.names[int(k)])
            if cls is None:
                continue
            x1, y1, x2, y2 = (float(np.clip(v / INPUT_PX, 0, 1)) for v in b)
            if (x2 - x1) * (y2 - y1) > 0:
                dets.append((cls, Box(x1, y1, x2, y2), float(c)))
        return rider_merge(group_nms(dets))

    def step(self, frame, t_s, v_ego):
        level, t = self.eng.update(self.detect(frame), float(t_s), math.nan if v_ego is None else float(v_ego))
        if t is None:
            return level, None
        h, w = frame.shape[:2]
        return level, {"box": (t.box.l * w, t.box.t * h, t.box.r * w, t.box.b * h), "range": None if math.isnan(t.distance) else t.distance,
                       "conf": t.score, "cls": TO_APP[t.cls], "track_id": t.id}
