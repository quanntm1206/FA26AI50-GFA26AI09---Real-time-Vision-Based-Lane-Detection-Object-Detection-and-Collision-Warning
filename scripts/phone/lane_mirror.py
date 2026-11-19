"""Python mirrors of the app lane path after the model (app_fps_protocol_v1 amendments 1d, 2 and 4): UfldV2Decoder.kt, the cleanImage
wrapper of LaneCleaner.kt (the cleaner itself is scripts/phone/lane_clean.py), LaneSmoother.kt and LaneInterpolator.kt, and (amendment 4)
LaneCurve.kt + LaneCleaner.cleanImageCurves (LaneCurveMirror, clean_image_curves) and LaneSmootherV3.kt (LaneSmootherV3Mirror), and
LaneSchedule.kt (schedule_every_nth / schedule_capped / schedule_with_policy, amendment 4 L3 lane_every_max), and (amendment 4b)
LaneRowFilter.kt (lane_row_filter, C1) and LaneOcclusion.kt (lane_occlusion, O1), and (amendment 5) the decoder window of
UfldV2Decoder.kt (decode_ufldv2 window, SD) and LaneHudSmoother.kt (LaneHudSmootherMirror, HS), with the
same constants, rounding rules (Kotlin Float.roundToInt = floor(v + 0.5)) and order of operations. numpy only; no cv2 / onnxruntime.

Points are (x, y) tuples, a lane is a list of points, a result is a list of lanes. Coordinates are those the Kotlin class sees:
decoder output = CULane 1640x590 pixels (bottom -> top), cleaner / smoother / interpolator = image (bitmap) pixels.
Arithmetic is float64 (Kotlin smoother / interpolator use Float): the difference is ~1e-5 px, far below the 0.5 px fixture tolerance.

Shared fixtures (apps/android/app/src/test/resources/lane_mirror_fixtures_v1.json) are checked here and by LaneMirrorFixtureTest.kt:

  python scripts/phone/lane_mirror.py --fixtures apps/android/app/src/test/resources/lane_mirror_fixtures_v1.json [--tol 0.001]

Prints one JSON line {"cases": n, "failures": k, ...} and exits 1 when a fixture is not reproduced.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lane_clean  # noqa: E402  (LaneCleaner.kt mirror)
from box_flicker import OneEuroFilterMirror  # noqa: E402  (OneEuroFilter of BoxSmoother.kt, the 1 Euro filter of HS)

ORI_W = 1640.0
ORI_H = 590.0
CUT = 270.0
FLT_MAX = 3.4028234663852886e38  # Kotlin Float.MAX_VALUE


def _rnd(v: float) -> int:
    """Kotlin Float.roundToInt (Math.round): half up, not Python's banker's rounding."""
    return int(math.floor(v + 0.5))


def _f32(v: float) -> float:
    return float(np.float32(v))


# ---------------------------------------------------------------- UfldV2Decoder


def row_y(i: int, rows: int) -> float:
    """UfldV2Decoder.rowY: CULane y of row anchor i (i = 0 at the bottom, 590; i = rows - 1 at the top, 270)."""
    return (1.0 - i / (rows - 1)) * (ORI_H - CUT) + CUT


def _split_outputs(outputs, lanes: int, rows: int, grid: int) -> tuple[np.ndarray, np.ndarray]:
    """Student output -> (loc [lanes, rows, grid], exist [lanes, rows, 2]) float32.

    The student has ONE flat output tensor [1, lanes*rows*(grid+2)] = loc then exist (scripts/lane/ufldv2_student.py); accepted as the
    only value of `outputs`, or under the key "logits". Already split arrays are accepted under "loc" and "exist"."""
    loc_n, ex_n = lanes * rows * grid, lanes * rows * 2
    if "loc" in outputs and "exist" in outputs:
        loc = np.asarray(outputs["loc"], dtype=np.float32)
        ex = np.asarray(outputs["exist"], dtype=np.float32)
        if loc.size != loc_n or ex.size != ex_n:
            raise ValueError(f"loc {loc.size} / exist {ex.size} != {loc_n} / {ex_n}")
        return loc.reshape(lanes, rows, grid), ex.reshape(lanes, rows, 2)
    if "logits" in outputs:
        flat = outputs["logits"]
    elif len(outputs) == 1:
        flat = next(iter(outputs.values()))
    else:
        raise ValueError(f"cannot pick the logits tensor from outputs {sorted(outputs)}")
    flat = np.asarray(flat, dtype=np.float32).reshape(-1)
    if flat.size != loc_n + ex_n:
        raise ValueError(f"logits {flat.size} != {loc_n + ex_n}")
    return flat[:loc_n].reshape(lanes, rows, grid), flat[loc_n:].reshape(lanes, rows, 2)


def decode_ufldv2(outputs: dict, grid: int, lanes: int = 4, rows: int = 72, min_points: int = 2, window: int = 1) -> list[list[tuple[float, float]]]:
    """UfldV2Decoder.decode. Per present row (exist[1] > exist[0]): argmax cell (first maximum), then the softmax-weighted mean cell over
    argmax +- window (clamped to the grid; window 1 = the decoder before amendment 5, 2 / 3 = SD); x = mean * (1640 - 1) / (grid - 1),
    y = row_y(i, rows). Lanes with < min_points points are skipped.
    Output: per kept lane slot (left -> right) points (x, y) in CULane 1640x590 pixels, bottom -> top."""
    if window < 1:
        raise ValueError(f"window {window}")
    loc, ex = _split_outputs(outputs, lanes, rows, grid)
    out: list[list[tuple[float, float]]] = []
    for l in range(lanes):
        pts: list[tuple[float, float]] = []
        for i in range(rows):
            if ex[l, i, 1] <= ex[l, i, 0]:
                continue
            cells = loc[l, i]
            best = int(np.argmax(cells))
            lo, hi = max(0, best - window), min(grid - 1, best + window)
            w = np.exp((cells[lo:hi + 1] - cells[best]).astype(np.float64))  # float32 difference, as Kotlin, then Double
            w_sum = 0.0
            k_sum = 0.0
            for k, wk in zip(range(lo, hi + 1), w):
                w_sum += float(wk)
                k_sum += float(wk) * k
            pts.append((k_sum / w_sum * (ORI_W - 1) / (grid - 1), row_y(i, rows)))
        if len(pts) >= min_points:
            out.append(pts)
    return out


def logits_from_sparse(case: dict) -> np.ndarray:
    """Flat float32 logits of a fixture decoder case (format in the fixture file note): loc = fill, exist = [5, -5] (absent), then the
    case's `cells` [lane, row, cell, value] and `exist` [lane, row, e0, e1] overrides."""
    lanes, rows, grid = case["lanes"], case["rows"], case["grid"]
    loc = np.full((lanes, rows, grid), case["fill"], dtype=np.float32)
    ex = np.zeros((lanes, rows, 2), dtype=np.float32)
    ex[..., 0], ex[..., 1] = 5.0, -5.0
    for l, r, c, v in case["cells"]:
        loc[l, r, c] = v
    for l, r, e0, e1 in case["exist"]:
        ex[l, r, 0], ex[l, r, 1] = e0, e1
    return np.concatenate([loc.reshape(-1), ex.reshape(-1)])


def map_to_bitmap(lanes, crop_left: float, crop_top: float, crop_w: float, crop_h: float) -> list[list[tuple[float, float]]]:
    """CULane pixels -> bitmap pixels as the runtimes do (crop.left + u * crop.width / 1640, crop.top + v * crop.height / 590), as Float."""
    return [[(_f32(crop_left + u * crop_w / ORI_W), _f32(crop_top + v * crop_h / ORI_H)) for u, v in ln] for ln in lanes]


# ---------------------------------------------------------------- LaneCleaner.cleanImage


def clean_image(lanes, sx: float, sy: float, x0: float = 0.0, y0: float = 0.0) -> list[list[tuple[float, float]]]:
    """LaneCleaner.cleanImage: image pixels -> CULane scale ((x - x0) / sx, (y - y0) / sy), lane_clean.clean (scale_x = 1, as Kotlin's
    clean(lanes) default), back to image pixels as Float."""
    conv = [[((_f32(x) - x0) / sx, (_f32(y) - y0) / sy) for x, y in ln] for ln in lanes]
    return [[(_f32(x * sx + x0), _f32(y * sy + y0)) for x, y in ln] for ln in lane_clean.clean(conv)]


# ---------------------------------------------------------------- LaneSmoother


def _norm(lane) -> list[tuple[float, float]]:
    return [(float(x), float(y)) for x, y in lane]


def mean_dx(a, b) -> float | None:
    """LaneSmoother.meanDx: mean |dx| over the rows (rounded y) present in both lanes; None with fewer than 2 shared rows."""
    bx = {_rnd(y): x for x, y in b}
    s = 0.0
    n = 0
    for x, y in a:
        xb = bx.get(_rnd(y))
        if xb is not None:
            s += abs(x - xb)
            n += 1
    return s / n if n >= 2 else None


def _top_of(pts) -> float:
    return min((p[1] for p in pts), default=FLT_MAX)


class _Tracked:
    __slots__ = ("points", "last_seen_ms", "top_y")

    def __init__(self, points, last_seen_ms, top_y):
        self.points, self.last_seen_ms, self.top_y = points, last_seen_ms, top_y


class LaneSmootherMirror:
    """LaneSmoother.kt. Defaults are the v2 settings of the app (hold 400 ms, grow 0.3); v1 = hold_ms 0, grow_rate 1 (LaneSmootherMirror.v1())."""

    def __init__(self, alpha: float = 0.5, match_px: float = 70.0, hold_ms: int = 400, grow_rate: float = 0.3):
        self.alpha, self.match_px, self.hold_ms, self.grow_rate = alpha, match_px, hold_ms, grow_rate
        self._prev: list[_Tracked] = []

    @classmethod
    def v1(cls, alpha: float = 0.5, match_px: float = 70.0) -> "LaneSmootherMirror":
        return cls(alpha, match_px, 0, 1.0)

    @classmethod
    def v2(cls, alpha: float = 0.5, match_px: float = 70.0) -> "LaneSmootherMirror":
        return cls(alpha, match_px, 400, 0.3)

    def reset(self) -> None:
        self._prev = []

    def smooth(self, lanes, t_ms: int = 0) -> list[list[tuple[float, float]]]:
        prev = self._prev
        used = [False] * len(prev)
        nxt: list[_Tracked] = []
        out: list[list[tuple[float, float]]] = []
        for ln in lanes:
            ln = _norm(ln)
            best, best_d = -1, FLT_MAX
            for j, p in enumerate(prev):
                if used[j]:
                    continue
                d = mean_dx(ln, p.points)
                if d is None:
                    continue
                if d < best_d:
                    best_d, best = d, j
            if best < 0 or best_d > self.match_px:
                nxt.append(_Tracked(ln, t_ms, _top_of(ln)))
                out.append(ln)
                continue
            used[best] = True
            old = prev[best]
            px = {_rnd(y): x for x, y in old.points}
            pts = []
            for x, y in ln:
                xp = px.get(_rnd(y))
                pts.append((self.alpha * x + (1 - self.alpha) * xp, y) if xp is not None else (x, y))
            top = _top_of(pts)
            if self.grow_rate < 1.0:
                # shrinks at once, grows at grow_rate per result; only drops points the model did output
                if top < old.top_y:
                    top = old.top_y + self.grow_rate * (top - old.top_y)
                pts = [p for p in pts if p[1] >= top - 0.5]
            nxt.append(_Tracked(pts, t_ms, top))
            out.append(pts)
        held: list[list[tuple[float, float]]] = []
        if self.hold_ms > 0:
            for j, p in enumerate(prev):
                if used[j] or t_ms - p.last_seen_ms > self.hold_ms:
                    continue
                held.append(p.points)
                nxt.append(p)
        self._prev = nxt
        return out + held if held else out


# ---------------------------------------------------------------- LaneInterpolator


class LaneInterpolatorMirror:
    """LaneInterpolator.kt (HUD only): push(lanes, t_ms), at(t_ms), reset()."""

    def __init__(self, match_px: float = 70.0):
        self.match_px = match_px
        self.reset()

    def reset(self) -> None:
        self._r0 = None
        self._t0 = 0
        self._r1 = None
        self._t1 = 0

    def push(self, lanes, t_ms: int) -> None:
        self._r0, self._t0 = self._r1, self._t1
        self._r1, self._t1 = [_norm(ln) for ln in lanes], t_ms

    def at(self, t_ms: int) -> list[list[tuple[float, float]]]:
        b = self._r1
        if b is None:
            return []
        a = self._r0
        if a is None:
            return b
        f = 1.0 if self._t1 == self._t0 else min(1.0, max(0.0, (t_ms - self._t1) / (self._t1 - self._t0)))
        used = [False] * len(a)
        out = []
        for ln in b:
            best, best_d = -1, FLT_MAX
            for j, p in enumerate(a):
                if used[j]:
                    continue
                d = mean_dx(ln, p)
                if d is None:
                    continue
                if d < best_d:
                    best_d, best = d, j
            if best < 0 or best_d > self.match_px:
                out.append(ln)
                continue
            used[best] = True
            x0 = {_rnd(y): x for x, y in a[best]}
            pts = []
            for x1, y in ln:
                xo = x0.get(_rnd(y))
                pts.append((xo + f * (x1 - xo), y) if xo is not None else (x1, y))
            out.append(pts)
        return out


# ---------------------------------------------------------------- LaneCurve (amendment 4, L1)

_GRID_EPS = 1e-9
_END_EPS = 1e-6


@dataclass(frozen=True)
class LaneCurveMirror:
    """LaneCurve.kt: x(y) = c0 + c1 t + c2 t^2, t = (y - YC) / YS (YC, YS of lane_clean = LaneCleaner), valid for y in [y_min, y_max]."""

    c0: float
    c1: float
    c2: float
    y_min: float
    y_max: float

    YC = lane_clean.YC
    YS = lane_clean.YS

    def x(self, y: float) -> float:
        t = (y - self.YC) / self.YS
        return self.c0 + self.c1 * t + self.c2 * t * t

    def sample(self, step_px: float = 10.0) -> list[tuple[float, float]]:
        """Points (x, y) every step_px of y from y_max up to y_min (Float-rounded like Kotlin); y_min itself last when it is not on the
        grid; one point when y_max == y_min, none when y_max < y_min."""
        if step_px <= 0:
            raise ValueError(f"step_px {step_px}")
        if self.y_max < self.y_min:
            return []
        n = math.floor((self.y_max - self.y_min) / step_px + _GRID_EPS) + 1
        out = []
        for k in range(n):
            y = self.y_max - k * step_px
            out.append((_f32(self.x(y)), _f32(y)))
        if self.y_max - (n - 1) * step_px - self.y_min > _END_EPS:
            out.append((_f32(self.x(self.y_min)), _f32(self.y_min)))
        return out

    def to_image(self, sx: float, sy: float, x0: float = 0.0, y0: float = 0.0) -> "LaneCurveMirror":
        """LaneCurve.toImage: the curve after x' = x sx + x0, y' = y sy + y0, exact coefficients in the (YC, YS) parametrisation of y'."""
        if sx <= 0 or sy <= 0:
            raise ValueError(f"scale {sx}, {sy}")
        b = 1.0 / sy
        a = (self.YC * (1.0 - sy) - y0) / (sy * self.YS)
        return LaneCurveMirror(
            x0 + sx * (self.c0 + self.c1 * a + self.c2 * a * a),
            sx * (self.c1 * b + 2.0 * self.c2 * a * b),
            sx * self.c2 * b * b,
            self.y_min * sy + y0,
            self.y_max * sy + y0,
        )

    @classmethod
    def from_points(cls, points) -> "LaneCurveMirror":
        """Curve of a lane the cleaner output (points on its final quadratic): the same least-squares fit on those points gives the
        coefficients back (same rows -> same line / quadratic decision), y range = smallest / largest y of the points."""
        pts = [(float(x), float(y)) for x, y in points]
        if len(pts) < 2:
            raise ValueError("a curve needs at least 2 points")
        c = lane_clean._fit(pts)
        ys = [p[1] for p in pts]
        return cls(c[0], c[1], c[2], min(ys), max(ys))


def curve_from_json(d: dict) -> LaneCurveMirror:
    """Fixture format {"c": [c0, c1, c2], "y": [y_min, y_max]}."""
    return LaneCurveMirror(float(d["c"][0]), float(d["c"][1]), float(d["c"][2]), float(d["y"][0]), float(d["y"][1]))


def clean_image_curves(lanes, sx: float, sy: float, x0: float = 0.0, y0: float = 0.0) -> list[LaneCurveMirror]:
    """LaneCleaner.cleanImageCurves: the lanes clean_image keeps, as curves in image pixels (same conversion to the CULane scale, the
    cleaner's final fit, then LaneCurve.toImage)."""
    out = []
    for ln in lanes:
        conv = [((_f32(x) - x0) / sx, (_f32(y) - y0) / sy) for x, y in ln]
        r = lane_clean.fit_lane(conv)
        if len(r) < lane_clean.MIN_POINTS:
            continue
        out.append(LaneCurveMirror.from_points(r).to_image(sx, sy, x0, y0))
    return out


# ---------------------------------------------------------------- LaneSmootherV3 (amendment 4, L2)

PROCESS_NOISE = (4.0, 2.0, 1.0)         # px^2 per lane result, (c0, c1, c2)
MEASUREMENT_NOISE = (25.0, 16.0, 9.0)   # px^2
EGO_L, EGO_R, ADJ_L, ADJ_R = 0, 1, 2, 3


class _V3Slot:
    __slots__ = ("c", "p", "y_min", "y_max", "last_seen_ms", "pending")

    def __init__(self, m: LaneCurveMirror, t_ms: int):
        self.c = [m.c0, m.c1, m.c2]
        self.p = list(MEASUREMENT_NOISE)
        self.y_min, self.y_max, self.last_seen_ms, self.pending = m.y_min, m.y_max, t_ms, None

    def x(self, y: float) -> float:
        t = (y - LaneCurveMirror.YC) / LaneCurveMirror.YS
        return self.c[0] + self.c[1] * t + self.c[2] * t * t


class LaneSmootherV3Mirror:
    """LaneSmootherV3.kt (lane_smooth=v3): slots ego-L, ego-R, adj-L, adj-R by x at y_ref = crop_top + y_ref_frac * crop_h relative to
    the image centre (curves not covering y_ref are ignored); per slot a constant-position Kalman filter on (c0, c1, c2); a measurement
    more than gate_px from the prediction at y_ref is ignored (slot held) unless the previous result of the slot was also gated out and
    is within gate_px of it (new track); y_min moves toward the measurement's by shrink_rate / grow_rate of the difference per result;
    a slot without an accepted measurement is held up to hold_ms, then dropped; one output lane per slot."""

    def __init__(self, hold_ms: int = 400, grow_rate: float = 0.3, shrink_rate: float = 0.3, gate_px: float = 60.0,
                 y_ref_frac: float = 0.85):
        self.hold_ms, self.grow_rate, self.shrink_rate = hold_ms, grow_rate, shrink_rate
        self.gate_px, self.y_ref_frac = gate_px, y_ref_frac
        self._slots: list[_V3Slot | None] = [None] * 4

    def reset(self) -> None:
        self._slots = [None] * 4

    @staticmethod
    def _assign(curves, centre_x: float, y_ref: float) -> list:
        left, right = [], []
        for c in curves:
            if y_ref < c.y_min or y_ref > c.y_max:
                continue
            x = c.x(y_ref)
            if math.isnan(x):
                continue
            (left if x < centre_x else right).append((x, c))
        left.sort(key=lambda e: -e[0])    # nearest to the centre first; stable
        right.sort(key=lambda e: e[0])

        def pick(lst, i):
            return lst[i][1] if i < len(lst) else None

        return [pick(left, 0), pick(right, 0), pick(left, 1), pick(right, 1)]

    def smooth_curves(self, curves, t_ms: int, image_w: float, crop_top: float, crop_h: float) -> list[LaneCurveMirror]:
        y_ref = crop_top + self.y_ref_frac * crop_h
        meas = self._assign(curves, image_w / 2.0, y_ref)
        for i in range(4):
            s = self._slots[i]
            if s is not None and t_ms - s.last_seen_ms > self.hold_ms:
                s = None
                self._slots[i] = None
            m = meas[i]
            if s is None:
                if m is not None:
                    self._slots[i] = _V3Slot(m, t_ms)
                continue
            for k in range(3):
                s.p[k] += PROCESS_NOISE[k]
            if m is None:
                s.pending = None
                continue
            mx = m.x(y_ref)
            if abs(mx - s.x(y_ref)) <= self.gate_px:
                s.pending = None
                z = (m.c0, m.c1, m.c2)
                for k in range(3):
                    gain = s.p[k] / (s.p[k] + MEASUREMENT_NOISE[k])
                    s.c[k] += gain * (z[k] - s.c[k])
                    s.p[k] *= 1.0 - gain
                rate = self.shrink_rate if m.y_min > s.y_min else self.grow_rate
                s.y_min += rate * (m.y_min - s.y_min)
                s.y_max = m.y_max
                if s.y_min > s.y_max:
                    s.y_min = s.y_max
                s.last_seen_ms = t_ms
            elif s.pending is not None and abs(mx - s.pending.x(y_ref)) <= self.gate_px:
                self._slots[i] = _V3Slot(m, t_ms)
            else:
                s.pending = m
        return [LaneCurveMirror(s.c[0], s.c[1], s.c[2], s.y_min, s.y_max) for s in self._slots if s is not None]

    def smooth(self, curves, t_ms: int, image_w: float, crop_top: float, crop_h: float) -> list[list[tuple[float, float]]]:
        """Sampled (every 10 px) lanes of the live slots in slot order."""
        out = [c.sample() for c in self.smooth_curves(curves, t_ms, image_w, crop_top, crop_h)]
        return [ln for ln in out if ln]


# ---------------------------------------------------------------- LaneHudSmoother (amendment 5, HS)

HUD_SLOTS = 4
HUD_MIN_CUTOFF_HZ = 0.5      # 1 Euro filter (Casiez et al., CHI 2012, doi:10.1145/2207676.2208639)
HUD_BETA = 0.02
HUD_D_CUTOFF_HZ = 1.0
HUD_RESET_PX = 120.0         # a new x at y_ref further than this from the filtered lane restarts the slot
HUD_DROP_MS = 400            # a slot without a lane is drawn as last drawn this long, then dropped
HUD_LEVELS = 8
HUD_Y_REF_FRAC = 0.85
HUD_MATCH_PX = 70.0


def hud_fit_curve(points) -> LaneCurveMirror | None:
    """LaneHudSmoother.fitCurve: the least-squares curve through the lane's points (lane_clean._fit: a line below 5 points or 40 px of y),
    y range = smallest / largest y; None with fewer than 2 points."""
    pts = [(float(x), float(y)) for x, y in points]
    return LaneCurveMirror.from_points(pts) if len(pts) >= 2 else None


def hud_x_at(ys, xs, y: float) -> float:
    """LaneHudSmoother.xAt: x at y on the polyline (ys decreasing): linear between samples, the end value outside the range."""
    n = len(ys)
    if y >= ys[0]:
        return xs[0]
    if y <= ys[n - 1]:
        return xs[n - 1]
    for k in range(n - 1):
        if ys[k] >= y >= ys[k + 1]:
            dy = ys[k] - ys[k + 1]
            return xs[k] if dy <= 0.0 else xs[k] + (xs[k + 1] - xs[k]) * (ys[k] - y) / dy
    return xs[n - 1]


class _HudSlot:
    __slots__ = ("filters", "ys", "xs", "last_seen_ms")

    def __init__(self, filters, ys, xs, last_seen_ms):
        self.filters, self.ys, self.xs, self.last_seen_ms = filters, ys, xs, last_seen_ms


class LaneHudSmootherMirror:
    """LaneHudSmoother.kt (lane_hud_smooth=on, display only). Slots ego-L, ego-R, adj-L, adj-R by x at y_ref = crop_top + y_ref_frac *
    crop_h as LaneSmootherV3 (lanes not covering y_ref and surplus lanes are ignored); per slot the lane's fitted curve is sampled at 8
    levels evenly spaced from its near end (largest y) to its far end and each level's x goes through its own 1 Euro filter (frame time
    in seconds). A new x at y_ref more than reset_px from the filtered lane (x_at on the drawn samples) restarts the slot from the new
    lane; a slot without a lane is drawn as last drawn up to drop_ms after its last lane, then dropped. smooth() returns one lane per
    live slot in slot order, points (x, y) near -> far."""

    def __init__(self, min_cutoff_hz: float = HUD_MIN_CUTOFF_HZ, beta: float = HUD_BETA, d_cutoff_hz: float = HUD_D_CUTOFF_HZ,
                 reset_px: float = HUD_RESET_PX, drop_ms: int = HUD_DROP_MS, y_ref_frac: float = HUD_Y_REF_FRAC):
        self.min_cutoff_hz, self.beta, self.d_cutoff_hz = min_cutoff_hz, beta, d_cutoff_hz
        self.reset_px, self.drop_ms, self.y_ref_frac = reset_px, drop_ms, y_ref_frac
        self._slots: list[_HudSlot | None] = [None] * HUD_SLOTS

    def reset(self) -> None:
        self._slots = [None] * HUD_SLOTS

    @staticmethod
    def _levels(c: LaneCurveMirror) -> list[float]:
        span = c.y_max - c.y_min
        return [c.y_max - span * k / (HUD_LEVELS - 1) for k in range(HUD_LEVELS)]

    def _new_slot(self, c: LaneCurveMirror, t_ms: int, t_s: float) -> _HudSlot:
        filters = [OneEuroFilterMirror(self.min_cutoff_hz, self.beta, self.d_cutoff_hz) for _ in range(HUD_LEVELS)]
        ys = self._levels(c)
        return _HudSlot(filters, ys, [filters[k].filter(c.x(ys[k]), t_s) for k in range(HUD_LEVELS)], t_ms)

    def smooth(self, lanes, t_ms: int, image_w: float, crop_top: float, crop_h: float) -> list[list[tuple[float, float]]]:
        y_ref = crop_top + self.y_ref_frac * crop_h
        curves = [c for c in (hud_fit_curve(ln) for ln in lanes) if c is not None]
        meas = LaneSmootherV3Mirror._assign(curves, image_w / 2.0, y_ref)
        t_s = t_ms / 1000.0
        for i in range(HUD_SLOTS):
            s = self._slots[i]
            if s is not None and t_ms - s.last_seen_ms > self.drop_ms:
                s = None
                self._slots[i] = None
            m = meas[i]
            if m is None:
                continue
            if s is None or abs(m.x(y_ref) - hud_x_at(s.ys, s.xs, y_ref)) > self.reset_px:
                self._slots[i] = self._new_slot(m, t_ms, t_s)
                continue
            ys = self._levels(m)
            s.xs = [s.filters[k].filter(m.x(ys[k]), t_s) for k in range(HUD_LEVELS)]
            s.ys = ys
            s.last_seen_ms = t_ms
        return [[(s.xs[k], s.ys[k]) for k in range(HUD_LEVELS)] for s in self._slots if s is not None]


def hud_match_index(target, drawn, max_px: float = HUD_MATCH_PX) -> int | None:
    """LaneHudSmoother.matchIndex: index in `drawn` of the lane that is `target` after smoothing (smallest mean |dx| over the target's
    points inside the drawn lane's y range, >= 2 such points, <= max_px); None when there is none."""
    best, best_d = None, float("inf")
    for j, d in enumerate(drawn):
        if len(d) < 2:
            continue
        dys = [float(p[1]) for p in d]
        dxs = [float(p[0]) for p in d]
        if dys[0] < dys[-1]:
            dys.reverse()
            dxs.reverse()
        s, n = 0.0, 0
        for x, y in target:
            if y > dys[0] or y < dys[-1]:
                continue
            s += abs(x - hud_x_at(dys, dxs, float(y)))
            n += 1
        if n >= 2 and s / n < best_d:
            best_d, best = s / n, j
    return best if best is not None and best_d <= max_px else None


# ---------------------------------------------------------------- C1 row filter and O1 occlusion (amendment 4b)

ROWFILTER_MIN_CELLS = 2.0
ROWFILTER_SLOPE = 0.15
ROWFILTER_MAX_DROPS = 3
ROWFILTER_GRID = 100          # LaneRowFilter.DEFAULT_GRID: grid of the student's decoder; cell_px = image width / grid


def lane_row_filter(lanes, cell_px: float) -> list[list[tuple[float, float]]]:
    """LaneRowFilter.filter (C1). Per lane, points in the given order (bottom row up): the first point is kept; a point is dropped when
    |dx| to the previous KEPT point > max(2 * cell_px, 0.15 * |dy|) (a point exactly at the limit is kept); the lane ends at the 3rd
    consecutive drop (that point and all later ones are discarded); a kept point resets the count. Empty lanes are dropped, a one-point
    lane is passed on. cell_px and the points are in the same pixels (the app: bitmap pixels, cell_px = bitmap width / 100)."""
    if not cell_px > 0:
        raise ValueError(f"cell_px {cell_px}")
    min_dx = ROWFILTER_MIN_CELLS * cell_px
    out = []
    for ln in lanes:
        kept: list[tuple[float, float]] = []
        drops = 0
        for x, y in ln:
            if not kept:
                kept.append((float(x), float(y)))
                continue
            px, py = kept[-1]
            if abs(x - px) > max(min_dx, ROWFILTER_SLOPE * abs(y - py)):
                drops += 1
                if drops >= ROWFILTER_MAX_DROPS:
                    break
                continue
            drops = 0
            kept.append((float(x), float(y)))
        if kept:
            out.append(kept)
    return out


OCC_VEHICLE_CLASSES = ("car", "truck", "bus", "motorcycle")     # class names as tracks.csv / the detector write them
OCC_MIN_CONF = 0.3
OCC_DROP_SHARE = 0.5


def occlusion_vehicle_boxes(boxes) -> list[tuple[float, float, float, float]]:
    """(x1, y1, x2, y2) of the boxes O1 uses. A box is (x1, y1, x2, y2, conf, cls): vehicle class and conf >= 0.3."""
    return [(float(b[0]), float(b[1]), float(b[2]), float(b[3])) for b in boxes if b[5] in OCC_VEHICLE_CLASSES and float(b[4]) >= OCC_MIN_CONF]


def _in_box(b, x: float, y: float) -> bool:
    return b[0] <= x <= b[2] and b[1] <= y <= b[3]


def lane_occlusion(lanes, boxes) -> list[list[tuple[float, float]]]:
    """LaneOcclusion.apply (O1). Vehicle boxes only; a point is inside when x1 <= x <= x2 and y1 <= y <= y2. Per lane (bottom row up):
    dropped when >= 50 % of its points are inside; else cut at the first inside point: only the points before it with y > the bottom edge
    (y2, the largest y2 of the boxes holding that point) stay; a lane left without points is dropped. Lanes with no point inside are
    returned as they are; without vehicle boxes the input is returned unchanged."""
    veh = occlusion_vehicle_boxes(boxes)
    if not veh:
        return lanes
    out = []
    for ln in lanes:
        pts = [(float(x), float(y)) for x, y in ln]
        if not pts:
            continue
        flags = [any(_in_box(b, x, y) for b in veh) for x, y in pts]
        inside = sum(flags)
        if inside == 0:
            out.append(pts)
            continue
        if inside >= OCC_DROP_SHARE * len(pts):
            continue
        first = flags.index(True)
        fx, fy = pts[first]
        cut = max(b[3] for b in veh if _in_box(b, fx, fy))
        kept = [p for p in pts[:first] if p[1] > cut]
        if kept:
            out.append(kept)
    return out


# ---------------------------------------------------------------- lane spacing (LaneSchedule.kt, amendments 1g and 4)

SCHEDULE_DIST_M = 3.0
SCHEDULE_MIN_N = 2
SCHEDULE_MAX_N = 8
SCHEDULE_FALLBACK_N = 3
SCHEDULE_MIN_SPEED_MPS = 0.5
NO_CAP = 0


def schedule_every_nth(speed_mps: float | None, fps: float) -> int:
    """LaneSchedule.everyNth: N = round(3 m / v x fps) clamped to 2..8, 3 without a speed or an FPS estimate."""
    if speed_mps is None or math.isnan(speed_mps) or math.isnan(fps) or fps <= 0.0:
        return SCHEDULE_FALLBACK_N
    n = _rnd(SCHEDULE_DIST_M / max(speed_mps, SCHEDULE_MIN_SPEED_MPS) * fps)
    return min(max(n, SCHEDULE_MIN_N), SCHEDULE_MAX_N)


def schedule_capped(n: int, cap: int) -> int:
    """LaneSchedule.capped (lane_every_max): 0 = no cap, else 2..8, which limits n."""
    if cap != NO_CAP and not SCHEDULE_MIN_N <= cap <= SCHEDULE_MAX_N:
        raise ValueError(f"lane_every_max {cap}")
    return n if cap == NO_CAP else min(n, cap)


def schedule_with_policy(policy_n: int, speed_mps: float | None, fps: float, cap: int = NO_CAP) -> int:
    """LaneSchedule.withPolicy: max(thermal policy N, speed N), then the cap."""
    return schedule_capped(max(policy_n, schedule_every_nth(speed_mps, fps)), cap)


# ---------------------------------------------------------------- fixtures


def _lane_diff(expected, actual, tol: float) -> str | None:
    if len(expected) != len(actual):
        return f"lane count {len(actual)} != {len(expected)}"
    for l, (e, a) in enumerate(zip(expected, actual)):
        if len(e) != len(a):
            return f"lane {l} point count {len(a)} != {len(e)}"
        for i, ((ex, ey), (ax, ay)) in enumerate(zip(e, a)):
            if abs(ex - ax) > tol or abs(ey - ay) > tol:
                return f"lane {l} point {i}: got ({ax:.4f}, {ay:.4f}) expected ({ex:.4f}, {ey:.4f})"
    return None


def run_fixtures(fx: dict, tol: float) -> list[dict]:
    """Run every case of the fixture file through the mirrors; one {"case", "kind", "error"} row per case (error None = reproduced)."""
    rows = []
    for c in fx["decoder"]:
        out = decode_ufldv2({"logits": logits_from_sparse(c)}, grid=c["grid"], lanes=c["lanes"], rows=c["rows"], min_points=c["min_points"],
                            window=c.get("window", 1))
        rows.append({"case": c["name"], "kind": "decoder", "error": _lane_diff(c["expected"], out, tol)})
    for c in fx["smoother"]:
        sm = LaneSmootherMirror(**c["params"])
        err = None
        for i, (st, exp) in enumerate(zip(c["steps"], c["expected"])):
            err = _lane_diff(exp, sm.smooth(st["lanes"], st["t_ms"]), tol)
            if err:
                err = f"step {i}: {err}"
                break
        rows.append({"case": c["name"], "kind": "smoother", "error": err})
    for c in fx["interpolator"]:
        ip = LaneInterpolatorMirror(c["match_px"])
        for p in c["pushes"]:
            ip.push(p["lanes"], p["t_ms"])
        err = None
        for i, q in enumerate(c["queries"]):
            err = _lane_diff(q["expected"], ip.at(q["t_ms"]), tol)
            if err:
                err = f"query {i}: {err}"
                break
        rows.append({"case": c["name"], "kind": "interpolator", "error": err})
    for c in fx.get("curve", []):
        curve = curve_from_json(c)
        if "to_image" in c:
            m = c["to_image"]
            curve = curve.to_image(m["sx"], m["sy"], m["x0"], m["y0"])
        err = None
        for y, xe in c["x_at"]:
            if abs(curve.x(y) - xe) > tol:
                err = f"x({y}) = {curve.x(y):.4f} expected {xe:.4f}"
                break
        if err is None:
            err = _lane_diff([c["expected"]], [curve.sample(c["step_px"])], tol)
        rows.append({"case": c["name"], "kind": "curve", "error": err})
    for c in fx.get("smoother_v3", []):
        sm = LaneSmootherV3Mirror(**c["params"])
        ctx = c["context"]
        err = None if len(c["steps"]) == len(c["expected"]) else "steps vs expected length"
        for i, (st, exp) in enumerate(zip(c["steps"], c["expected"])):
            if err:
                break
            out = sm.smooth([curve_from_json(k) for k in st["curves"]], st["t_ms"], ctx["image_w"], ctx["crop_top"], ctx["crop_h"])
            err = _lane_diff(exp, out, tol)
            if err:
                err = f"step {i}: {err}"
        rows.append({"case": c["name"], "kind": "smoother_v3", "error": err})
    for c in fx.get("row_filter", []):
        rows.append({"case": c["name"], "kind": "row_filter", "error": _lane_diff(c["expected"], lane_row_filter(c["lanes"], c["cell_px"]), tol)})
    for c in fx.get("occlusion", []):
        rows.append({"case": c["name"], "kind": "occlusion", "error": _lane_diff(c["expected"], lane_occlusion(c["lanes"], c["boxes"]), tol)})
    for c in fx.get("hud_smoother", []):
        sm = LaneHudSmootherMirror(**c["params"])
        ctx = c["context"]
        err = None if len(c["steps"]) == len(c["expected"]) else "steps vs expected length"
        for i, (st, exp) in enumerate(zip(c["steps"], c["expected"])):
            if err:
                break
            err = _lane_diff(exp, sm.smooth(st["lanes"], st["t_ms"], ctx["image_w"], ctx["crop_top"], ctx["crop_h"]), tol)
            if err:
                err = f"step {i}: {err}"
        rows.append({"case": c["name"], "kind": "hud_smoother", "error": err})
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fixtures", required=True, help="lane_mirror_fixtures_v1.json")
    ap.add_argument("--tol", type=float, default=1e-3, help="max |dx|, |dy| per point (px); the Kotlin test uses the file's tolerance_px")
    a = ap.parse_args(argv)
    fx = json.loads(Path(a.fixtures).read_text(encoding="utf-8"))
    rows = run_fixtures(fx, a.tol)
    bad = [r for r in rows if r["error"]]
    print(json.dumps({"cases": len(rows), "failures": len(bad), "tol_px": a.tol, "failed": bad}))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
