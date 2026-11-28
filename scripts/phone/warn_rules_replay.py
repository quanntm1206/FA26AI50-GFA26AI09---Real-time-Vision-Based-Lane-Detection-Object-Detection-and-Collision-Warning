"""amendment 19 offline: replay the app's warning level on phone KITTI runs (tracks.csv) and two candidate rules.

Variants (one phone-format run folder per (variant, run), run_config lead = rep_<variant>):
  base    mirror of the app: TtcEkfH (ScaleEkf height-only + TtcHysteresis + closing gate + pruning, as TtcFilters.kt) fed with the logged
          v2m_m and box height, then the on40 stage gate on the lead row (TtcGate.stageGate, no ego speed, as TracksCsv.row).
          `level` and `ttc_s` are replaced by the mirror values.
  P_vru3  persistence filter on the LOGGED level (no mirror): per track, in video_ms order, a VRU row (pedestrian, rider, bicycle,
          motorcycle) keeps its level only after >= 3 consecutive rows with logged level >= 1, else level 0. Other classes unchanged.
  U1      base, but the hysteresis input is the EKF lower bound rate - Z * sigma_rate (Z = 1.0, sigma_rate = sqrt(max(P11, 0))).
          The closing-gate zeroing of the rate happens before the subtraction. `level` and `ttc_s` are replaced as in base.
Every TTC parameter is read from apps/android/app/src/proto/assets/depth_ttc_v1.json (key `ttc`). `--feed det` leaves the rows with
predicted == 1 out of the filter (level 0, no ttc). Rows without v2m_m are never fed (level 0, no ttc). The lead row has level 0 whenever
its gated ttc is None (also when the filter has no ttc), as TracksCsv.row does. Frames are the distinct video_ms values of the csv; the app's
prune also runs on frames without rows, which a csv cannot show.
Also writes <out>/mirror_check.json: base vs the logged level / ttc_s, per run and in total.

  python scripts/phone/warn_rules_replay.py --runs E:/adastest_data/runs/amend14_kitti/D15on40_/B --out D:/FA26AI71_pipe/as_runs/v19
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
from camp_fcw import camp_alert  # noqa: E402  (amendment 67)

ROOT = Path(__file__).resolve().parents[2]
PARAMS_PATH = ROOT / "apps" / "android" / "app" / "src" / "proto" / "assets" / "depth_ttc_v1.json"

VRU = {"pedestrian", "rider", "bicycle", "motorcycle"}
VARIANTS = ("base", "P_vru3", "U1")
PERSIST_N = 3
U1_Z = 1.0
GATE_MAX_RANGE_M = 40.0       # TtcGate.MAX_RANGE_M_S1D
GATE_MAX_CLOSING_MPS = 25.0   # TtcGate.MAX_CLOSING_MPS


def load_params(path: Path | None = None) -> dict:
    """The `ttc` block of depth_ttc_v1.json (fps, warn_s, critical_s, min_closing_mps, max_ttc_s, kf)."""
    return json.loads((path or PARAMS_PATH).read_text(encoding="utf-8"))["ttc"]


class ScaleEkf:
    """TtcFilters.kt ScaleEkf (dtt.ttc_kf.ScaleEKF, height_only): state [l = ln scale, r = 1/TTC]."""

    def __init__(self, kf: dict):
        self.kf = kf
        self.l = self.r = 0.0
        self.p00 = self.p01 = self.p10 = self.p11 = 0.0
        self.t = 0.0
        self.started = False
        self.skips = 0
        self.age = 0

    @property
    def rate(self) -> float:
        return self.r

    @property
    def sigma_rate(self) -> float:
        return math.sqrt(max(self.p11, 0.0))

    def _init(self, t_now: float, m: float) -> None:
        kf = self.kf
        self.l, self.r = m, 0.0
        self.p00, self.p01, self.p10, self.p11 = kf["sigma_l0"] * kf["sigma_l0"], 0.0, 0.0, kf["sigma_r0"] * kf["sigma_r0"]
        self.t, self.skips, self.age, self.started = t_now, 0, 1, True

    def step(self, t_now: float, h: float, z_hint: float) -> str:
        kf = self.kf
        se = kf["sigma_e"]
        m = math.log(h)
        r_meas = 2 * se * se / (h * h)
        if not self.started or (t_now - self.t) > kf["max_gap_s"]:
            self._init(t_now, m)
            return "init"
        T = t_now - self.t
        rT = min(self.r * T, kf["max_rT"])
        xp0 = self.l - math.log(1 - rT)
        xp1 = self.r / (1 - rT)
        f01 = T / (1 - rT)
        f11 = 1 / ((1 - rT) * (1 - rT))
        sa = min(max(kf["sigma_a"] / max(z_hint, 1.0), kf["sa_min"]), kf["sa_max"])
        q00 = sa * sa * (T * T * T * T / 4)
        q01 = sa * sa * (T * T * T / 2)
        q11 = sa * sa * (T * T)
        a00 = self.p00 + f01 * self.p10
        a01 = self.p01 + f01 * self.p11
        a10 = f11 * self.p10
        a11 = f11 * self.p11
        pp00 = a00 + a01 * f01 + q00
        pp01 = a01 * f11 + q01
        pp10 = a10 + a11 * f01 + q01
        pp11 = a11 * f11 + q11
        self.t = t_now
        nu = m - xp0
        s = pp00 + r_meas
        if abs(nu) > math.log(kf["max_jump"]):
            self._init(t_now, m)
            return "reinit_jump"
        if nu * nu / s > kf["gate_nis"]:
            self.l, self.r = xp0, xp1
            self.p00, self.p01, self.p10, self.p11 = pp00, pp01, pp10, pp11
            self.skips += 1
            if self.skips > kf["max_skips"]:
                self._init(t_now, m)
                return "reinit_skips"
            self.age += 1
            return "gated"
        k0 = pp00 / s
        k1 = pp10 / s
        self.l = xp0 + k0 * nu
        self.r = xp1 + k1 * nu
        self.p00 = pp00 - k0 * pp00
        self.p01 = pp01 - k0 * pp01
        self.p10 = pp10 - k1 * pp00
        self.p11 = pp11 - k1 * pp01
        self.skips = 0
        self.age += 1
        return "update"


class TtcHysteresis:
    """TtcFilters.kt TtcHysteresis (dtt.ttc_kf.Hysteresis): on / off thresholds on the rate + minimum hold time of a level."""

    def __init__(self, warn_s: float, critical_s: float, warn_off_s: float, critical_off_s: float, hold_s: float):
        self.on1, self.off1 = 1 / warn_s, 1 / warn_off_s
        self.on2, self.off2 = 1 / critical_s, 1 / critical_off_s
        self.hold_s = hold_s
        self.cur = 0
        self.since = -1e9

    def step(self, x: float | None, t: float) -> int:
        if x is None or math.isnan(x):
            target0 = 0
        elif self.cur == 2:
            target0 = 2 if x > self.off2 else 1 if x > self.off1 else 0
        elif self.cur == 1:
            target0 = 2 if x >= self.on2 else 1 if x > self.off1 else 0
        else:
            target0 = 2 if x >= self.on2 else 1 if x >= self.on1 else 0
        target = self.cur if (target0 < self.cur and t - self.since < self.hold_s) else target0
        if target != self.cur:
            self.cur, self.since = target, t
        return self.cur


class _State:
    def __init__(self, ekf: ScaleEkf, hyst: TtcHysteresis, last_frame: int):
        self.ekf, self.hyst, self.last_frame = ekf, hyst, last_frame
        self.tau_hist: list[tuple[float, float]] = []   # amendment 66a: (t, tau = 1 / r) within the ettc window


ETTC_C_MIN, ETTC_C_MAX, ETTC_MIN_ENTRIES = -0.45, 2.0, 3


def ettc_from_tau(tau: float, slope: float) -> float:
    """amendment 66a: enhanced TTC from tau = 1 / r and the slope of tau over time. C = -(slope + 1) clipped to [-0.45, 2.0];
    |C| < 1e-6 -> tau; 1 + 2C <= 0 -> inf; else tau * (sqrt(1 + 2C) - 1) / C."""
    c = min(max(-(slope + 1.0), ETTC_C_MIN), ETTC_C_MAX)
    if abs(c) < 1e-6:
        return tau
    if 1.0 + 2.0 * c <= 0.0:
        return math.inf
    return tau * (math.sqrt(1.0 + 2.0 * c) - 1.0) / c


class TtcEkfH:
    """TtcFilters.kt TtcEkfH: one ScaleEkf + TtcHysteresis per track, min_age, closing gate, pruning.

    update(frame, objects) takes [(track_id, h_px, v2m_m)] and returns [(ttc_s | None, level, rate | None)] in the same order.
    u1_z None = base (hysteresis input = rate); u1_z = Z uses rate - Z * sigma_rate (U1).
    ettc_w (amendment 66a, seconds, None = off): hysteresis input 1 / ETTC from the tau = 1 / r history of the last ettc_w s
    (>= 3 entries), else r. Not combined with u1_z.
    """

    def __init__(self, p: dict, u1_z: float | None = None, ettc_w: float | None = None):
        if u1_z is not None and ettc_w is not None:
            raise ValueError("u1_z and ettc_w cannot be combined")
        self.p, self.u1_z, self.ettc_w = p, u1_z, ettc_w
        self.state: dict[int, _State] = {}
        self.gap_frames = round(p["kf"]["max_gap_s"] * p["fps"]) + 1   # Python round = Math.rint (half-even)

    def _ettc_input(self, st: _State, t: float, r: float | None) -> float | None:
        if r is None or r <= 0:
            st.tau_hist.clear()
            return r
        st.tau_hist.append((t, 1.0 / r))
        cut = t - self.ettc_w
        st.tau_hist = [e for e in st.tau_hist if e[0] >= cut]
        if len(st.tau_hist) < ETTC_MIN_ENTRIES:
            return r
        ts = np.array([e[0] for e in st.tau_hist], float)
        taus = np.array([e[1] for e in st.tau_hist], float)
        tc = ts - ts.mean()
        den = float(np.dot(tc, tc))
        if den <= 0:
            return r
        e = ettc_from_tau(1.0 / r, float(np.dot(tc, taus - taus.mean()) / den))
        return 0.0 if math.isinf(e) else 1.0 / e

    def update(self, frame: int, objects: list[tuple[int, float, float]], xfun=None) -> list[tuple[float | None, int, float | None]]:
        p, kf = self.p, self.p["kf"]
        out = []
        t = frame / p["fps"]
        for tid, h, z in objects:
            st = self.state.get(tid)
            if st is None:
                st = _State(ScaleEkf(kf), TtcHysteresis(p["warn_s"], p["critical_s"], kf["warn_off_s"], kf["critical_off_s"],
                                                       kf["min_hold_s"]), frame)
                self.state[tid] = st
            st.last_frame = frame
            st.ekf.step(t, h, z)
            r = st.ekf.rate if st.ekf.age >= kf["min_age"] else None
            if r is not None and r * z <= p["min_closing_mps"]:
                r = 0.0
            ttc = 1.0 / r if (r is not None and r > 0 and 1.0 / r <= p["max_ttc_s"]) else None
            x = r if (self.u1_z is None or r is None) else r - self.u1_z * st.ekf.sigma_rate
            if self.ettc_w is not None:
                x = self._ettc_input(st, t, r)
            if xfun is not None and r is not None:          # amendment 78 F78: hysteresis input from the fused rate
                x = xfun(tid, r, st.ekf.sigma_rate, z)
            out.append((ttc, st.hyst.step(x, t), r))
        alive = {tid for tid, _, _ in objects}
        for tid in [k for k, s in self.state.items() if k not in alive and s.last_frame < frame - self.gap_frames]:
            del self.state[tid]
        return out


def stage_gate(range_m: float | None, ttc: float | None) -> float | None:
    """TtcGate.stageGate, mode on40, no ego speed. A missing ttc stays missing."""
    if ttc is None or range_m is None or math.isnan(range_m) or range_m > GATE_MAX_RANGE_M:
        return None
    too_fast = range_m > 0.0 if ttc <= 0.0 else range_m / ttc > GATE_MAX_CLOSING_MPS
    return None if too_fast else ttc


def gate_lead(level: int, ttc: float | None, range_m: float | None) -> tuple[int, float | None]:
    """Lead row of TracksCsv.row (stageGated): gated ttc, and level 0 when it is None, else the hysteresis level."""
    g = stage_gate(range_m, ttc)
    return (0, None) if g is None else (level, g)


SUPPRESSORS = {"S2": ("v_min_kmh",), "S3": ("a_thr", "d0"), "S4": ("a_brake",), "S5": ("tau", "t_loom"),
              "S6": ("v_stop_kmh", "rep_s"), "S9": ("m", "hw"), "S10": ("p", "hw"),
              "S12": ("m",), "S13": ("k", "w", "rmax"), "S14": ("a",),
              "S15": ("a", "z0"), "S16": ("hw",),
              "S17u": ("m", "lanes"), "S17s": ("d", "v"), "S18": ("w", "a"), "S19j": ("m", "j")}
# S12 / S13 / S14: amendment 59; S15: amendment 61; S16: amendment 63; S17u / S17s / S18: amendment 69 (road2.csv of osm_context.py, ego)
OPTIONAL = {"S9": {"win": 1.0, "min_rows": 3.0}, "S10": {"win": 1.0, "min_rows": 3.0}}     # optional keys with their defaults
FOUR_WHEEL = {"car", "truck", "bus", "van"}     # S10: lead classes the view classifier (amendment 51b) applies to
EGO_COLS = {"S2": "ego_speed_mps", "S4": "ego_along_mps2", "S6": "ego_speed_mps", "S9": "ego_speed_mps",
            "S12": "ego_speed_mps", "S14": "ego_speed_mps", "S17u": "ego_speed_mps", "S17s": "ego_speed_mps", "S18": "ego_along_mps2",
            "S19j": "ego_speed_mps"}
S18_DECEL_SHARE = 0.7      # amendment 69b: share of decelerating ego samples in the window
S12_WIN_S, S12_MIN_ROWS, S12_VLAT_MPS = 1.0, 3, 0.5   # amendment 59: S12 1 s window, >= 3 rows, |v_lat_1s| < 0.5 m/s
S14_V_STOP_MPS, S14_WIN_S = 1.0, 1.0                  # amendment 59: S14 ego speed < 1 m/s, along accel max over the last 1 s
EGO_TOL_MS = 150.0
_LOOM_EPS = 1e-9
S16_WIN_S, S16_TTC_CAP_S = 1.0, 4.0                   # amendment 63: S16 1 s rate window, TTC cap (s)


def parse_suppress(spec: str) -> dict:
    """amendment 40: "S2:v_min_kmh=20;S3:a_thr=3,d0=2" -> {"S2": {"v_min_kmh": 20.0}, "S3": {"a_thr": 3.0, "d0": 2.0}}."""
    out: dict = {}
    for part in (p.strip() for p in spec.split(";")):
        if not part:
            continue
        name, sep, body = part.partition(":")
        name = name.strip()
        if not sep or name not in SUPPRESSORS or name in out:
            raise ValueError(f"bad suppressor {part!r}; use {sorted(SUPPRESSORS)} once each as NAME:key=value[,key=value]")
        kv: dict = {}
        for item in (i.strip() for i in body.split(",") if i.strip()):
            k, eq, v = item.partition("=")
            k = k.strip()
            opt = OPTIONAL.get(name, {})
            if not eq or (k not in SUPPRESSORS[name] and k not in opt) or k in kv:
                raise ValueError(f"bad parameter {item!r} for {name}; keys: {list(SUPPRESSORS[name]) + list(opt)}")
            kv[k] = float(v)
        missing = [k for k in SUPPRESSORS[name] if k not in kv]
        if missing:
            raise ValueError(f"{name} needs {missing}")
        for k, d in OPTIONAL.get(name, {}).items():
            kv.setdefault(k, d)
        out[name] = kv
    if not out:
        raise ValueError("empty --suppress")
    return out


def suppress_suffix(sup: dict | None) -> str:
    """Folder suffix of a suppress dict, e.g. {"S2": {"v_min_kmh": 20}, "S3": {"a_thr": 3, "d0": 2}} -> "_S2v20_S3a3d2"."""
    if not sup:
        return ""
    def one(n: str) -> str:
        if n == "S9":    # "_S9m9hw1.0"; win / min_rows are appended only when not at their defaults
            d = sup[n]
            s = f"m{d['m']:g}hw{float(d['hw'])!r}"
            for k, tag in (("win", "w"), ("min_rows", "n")):
                if d[k] != OPTIONAL["S9"][k]:
                    s += f"{tag}{d[k]:g}"
            return "_S9" + s
        if n == "S10":   # "_S10p0.9hw1.0" (amendment 58); win / min_rows appended only when not at their defaults
            d = sup[n]
            s = f"p{d['p']:g}hw{float(d['hw'])!r}"
            for k, tag in (("win", "w"), ("min_rows", "n")):
                if d[k] != OPTIONAL["S10"][k]:
                    s += f"{tag}{d[k]:g}"
            return "_S10" + s
        return "_" + n + "".join(f"{k[0]}{v:g}" for k, v in sup[n].items())
    return "".join(one(n) for n in SUPPRESSORS if n in sup)


def _loom_ok(hist: list, t_now: float, tau: float, t_loom: float) -> bool:
    """S5: >= 2 samples in the last t_loom s, all with rate >= tau, and least-squares slope dz/dt < 0."""
    win = [h for h in hist if h[0] >= t_now - t_loom - _LOOM_EPS]
    if len(win) < 2:
        return False
    t, r, z = (np.array(c, float) for c in zip(*win))
    if not np.all(r >= tau):     # NaN rate fails
        return False
    tc = t - t.mean()
    den = float(np.dot(tc, tc))
    return den > 0 and float(np.dot(tc, z - z.mean())) / den < 0


def _s9_block(hist: list, v_ego: float, m: float, hw: float, min_rows: int) -> bool:
    """S9: True when the window rows [(t, range_m, X)] show an oncoming-left track: closing > v_ego + m and median X < -hw."""
    if math.isnan(v_ego):
        return False
    t, r, x = (np.array(c, float) for c in zip(*hist)) if hist else (np.zeros(0),) * 3
    ok = np.isfinite(r) & np.isfinite(t)
    if ok.sum() < min_rows or np.isfinite(x).sum() < min_rows:
        return False
    tc = t[ok] - t[ok].mean()
    den = float(np.dot(tc, tc))
    if den <= 0:
        return False
    closing = -float(np.dot(tc, r[ok] - r[ok].mean())) / den
    xmed = float(np.median(x[np.isfinite(x)]))
    return closing > v_ego + m and xmed < -hw


def _s10_block(hist: list, p: float, hw: float, min_rows: int) -> bool:
    """S10 (amendment 58): True when the window rows [(t, p_front, X)] of the track show a car seen from the front (oncoming) on the left:
    median p_front >= p over >= min_rows rows with a p_front, and median X < -hw over >= min_rows rows with an X."""
    if not hist:
        return False
    pf = np.array([h[1] for h in hist], float)
    x = np.array([h[2] for h in hist], float)
    pf, x = pf[np.isfinite(pf)], x[np.isfinite(x)]
    if len(pf) < min_rows or len(x) < min_rows:
        return False
    return bool(np.median(pf) >= p and np.median(x) < -hw)


def _slope(t: np.ndarray, y: np.ndarray, min_rows: int) -> float:
    """Least-squares slope dy/dt over the rows with finite t and y; nan with fewer than min_rows rows or no time spread."""
    ok = np.isfinite(t) & np.isfinite(y)
    if ok.sum() < min_rows:
        return math.nan
    tc = t[ok] - t[ok].mean()
    den = float(np.dot(tc, tc))
    return float(np.dot(tc, y[ok] - y[ok].mean()) / den) if den > 0 else math.nan


def _s12_block(hist: list, v_ego: float, m: float, min_rows: int = S12_MIN_ROWS) -> bool:
    """S12 (amendment 59): window rows [(t, range_m, X)] show closing_1s > v_ego + m and |v_lat_1s| < 0.5 m/s (slope of X)."""
    if math.isnan(v_ego) or not hist:
        return False
    t, r, x = (np.array(c, float) for c in zip(*hist))
    slope_r, v_lat = _slope(t, r, min_rows), _slope(t, x, min_rows)
    if math.isnan(slope_r) or math.isnan(v_lat):
        return False
    return -slope_r > v_ego + m and abs(v_lat) < S12_VLAT_MPS


def _v_lat16(hist: list, hh: float, v0: float) -> float | None:
    """S16 (amendment 63): lateral rate of the window rows [(t, u, y2)] in time order, same math as klt_lateral.v_lat_klt with the
    box-centre shift: sum(du * H / (mean y2 - v0)) / sum(dt) over the consecutive pairs with mean y2 - v0 > 2 and dt > 0; None if no pair."""
    dx = dt = 0.0
    used = 0
    for (t0, u0, y0), (t1, u1, y1) in zip(hist, hist[1:]):
        du = u1 - u0
        den = 0.5 * (y0 + y1) - v0
        step = t1 - t0
        if not math.isfinite(du) or not math.isfinite(den) or den <= 2 or step <= 0:
            continue
        dx += du * hh / den
        dt += step
        used += 1
    return dx / dt if used else None


def miss_block_local(x_now: float, v: float | None, ttc: float | None, hw: float, ttc_cap: float = S16_TTC_CAP_S) -> bool:
    """S16 (amendment 63), same as klt_lateral.miss_block: True iff X_c = x_now + v * min(ttc, ttc_cap) stays outside [-hw, hw]
    on the side of x_now. v / ttc None or not finite -> False."""
    if v is None or ttc is None or not (math.isfinite(v) and math.isfinite(ttc) and math.isfinite(x_now)):
        return False
    xc = x_now + v * min(ttc, ttc_cap)
    return bool((x_now > hw and xc > hw) or (x_now < -hw and xc < -hw))


def road2_fn(road2: pd.DataFrame | None):
    """amendment 69a: road2.csv frame -> f(video_ms) = dict(two_way, lanes, dist_signal_ahead_m) of the nearest row within 500 ms, else None."""
    if road2 is None or not len(road2):
        return lambda ms: None
    r = road2.copy()
    for c in ("video_ms", "two_way", "lanes", "dist_signal_ahead_m"):
        r[c] = pd.to_numeric(r[c], errors="coerce")
    r = r.sort_values("video_ms", kind="stable").reset_index(drop=True)
    ms = r["video_ms"].to_numpy(float)
    tw, ln, ds = (r[c].fillna(-1).to_numpy(float) for c in ("two_way", "lanes", "dist_signal_ahead_m"))
    jn = pd.to_numeric(r["junction_ahead_m"], errors="coerce").fillna(-1).to_numpy(float) if "junction_ahead_m" in r else np.full(len(r), -1.0)

    def f(t_ms: float):
        i = int(np.argmin(np.abs(ms - t_ms)))
        if abs(ms[i] - t_ms) > 500.0:
            return None
        return {"two_way": tw[i] > 0, "lanes": ln[i], "dist_signal_ahead_m": ds[i], "junction_ahead_m": jn[i]}
    return f


def _s18_reacting(hist: list, t: float, w: float, a: float) -> bool:
    """amendment 69b: ego already decelerating: mean along over [t - w, t] <= -a and >= 70 % of those samples < 0 (>= 3 samples)."""
    v = [x for tt, x in hist if t - w - _LOOM_EPS <= tt <= t and math.isfinite(x)]
    if len(v) < 3:
        return False
    return float(np.mean(v)) <= -a and sum(1 for x in v if x < 0) >= S18_DECEL_SHARE * len(v)


def road_undivided_fn(road: pd.DataFrame | None):
    """amendment 78 S19j: road.csv frame -> f(video_ms) = True when the nearest row within 500 ms is matched (way_id >= 0) and NOT divided."""
    if road is None or not len(road):
        return lambda ms: False
    ms = pd.to_numeric(road["video_ms"], errors="coerce").to_numpy(float)
    wid = pd.to_numeric(road["way_id"], errors="coerce").fillna(-1).to_numpy(float)
    dv = pd.to_numeric(road["divided"], errors="coerce").fillna(0).to_numpy(float) > 0
    o = np.argsort(ms, kind="stable")
    ms, wid, dv = ms[o], wid[o], dv[o]

    def f(t_ms: float) -> bool:
        i = int(np.argmin(np.abs(ms - t_ms)))
        return bool(wid[i] >= 0 and not dv[i]) and abs(ms[i] - t_ms) <= 500.0
    return f


def road_divided_fn(road: pd.DataFrame | None):
    """amendment 59: road.csv frame (video_ms, divided, ...) -> f(video_ms) = divided flag of the nearest row within 500 ms, else False."""
    if road is None or not len(road):
        return lambda ms: False
    ms = pd.to_numeric(road["video_ms"], errors="coerce").to_numpy(float)
    dv = pd.to_numeric(road["divided"], errors="coerce").fillna(0).to_numpy(float) > 0
    o = np.argsort(ms, kind="stable")
    ms, dv = ms[o], dv[o]

    def f(t_ms: float) -> bool:
        i = int(np.argmin(np.abs(ms - t_ms)))
        return bool(dv[i]) and abs(ms[i] - t_ms) <= 500.0
    return f


def _s13_median_range(h: list, t_now: float, w: float) -> float:
    """S13: median finite range of the rows (t, range_m) of the lead track in the last w s (nan if none)."""
    r = np.array([v for t, v in h if t >= t_now - w - _LOOM_EPS and np.isfinite(v)], float)
    return float(np.median(r)) if len(r) else math.nan


def view_prob_map(view_probs: pd.DataFrame | None) -> dict:
    """{(video_ms, track_id): p_front} from a view_probs.csv frame (columns video_ms, track_id, p_front)."""
    if view_probs is None or not len(view_probs):
        return {}
    vm = pd.to_numeric(view_probs["video_ms"], errors="coerce").round().to_numpy(float)
    tk = pd.to_numeric(view_probs["track_id"], errors="coerce").to_numpy(float)
    pf = pd.to_numeric(view_probs["p_front"], errors="coerce").to_numpy(float)
    return {(int(a), int(b)): float(c) for a, b, c in zip(vm, tk, pf) if np.isfinite(a) and np.isfinite(b) and np.isfinite(c)}


def mirror(tr: pd.DataFrame, params: dict, variant: str = "base", feed: str = "all", u1_z: float = U1_Z,
           suppress: dict | None = None, calib: dict | None = None,
           view_probs: pd.DataFrame | None = None, road: pd.DataFrame | None = None,
           road2: pd.DataFrame | None = None, ettc_w: float | None = None, camp: str | None = None,
           fuse: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Level (int) and ttc (float, nan = none) of the app mirror for every row of `tr`, in row order. variant: base or U1 (z = u1_z).

    suppress (amendment 40, None = off): {"S2": {...}, ...} as parse_suppress; lowers a LEAD row's level to 0 after gate_lead.
    S2 / S4 read the ego columns `ego_speed_mps` / `ego_along_mps2` of `tr` (nan = no suppression); missing column raises.
    S2, S3, S5 apply to every lead row with level >= 1; S4 only to a row whose previous lead row of the track had (final) level 0.
    S9 (amendment 49) blocks new onsets only; it needs `calib` {"cx", "v0", "H"} (missing raises) and the columns x1, x2, range_m.
    S10 (amendment 58) blocks new onsets only, like S9: lead class car / truck / bus / van, median per-row P(front) of the track over the last `win` s
    (>= min_rows rows) >= p and median X < -hw. It needs `calib` (as S9), the columns x1, x2, cls and `view_probs` (view_probs.csv frame:
    video_ms, track_id, p_front); rows without a probability are skipped, none at all -> never blocks); missing calib / view_probs raises.
    S12 / S13 / S14 (amendment 59), S15 (amendment 61) and S16 (amendment 63) act on lead rows with level >= 1 after S2-S5, in the order
    S13, S9, S10, S12, S14, S15, S16, S6:
    S13 holds a track's onset back until its level >= 1 has held for k consecutive lead rows and the median range of the track over the
    last w s is <= rmax (the onset becomes that row); a non-lead row of the track or a level 0 row resets the count.
    S12 blocks a new onset when `road` (road.csv frame: video_ms, divided) says divided at that video_ms AND closing_1s > v_ego + m AND
    |v_lat_1s| < 0.5 m/s (1 s window of the S9 features, >= 3 rows, needs `calib` and the ego speed). S14 blocks a new onset when
    ego speed < 1 m/s AND max ego_along_mps2 over the last 1 s < a.
    S15 (amendment 61) blocks a new onset of a young track at far range: range_m > z0 AND the track's age (time since its FIRST row of any
    kind, lead or not) < a s; range nan never blocks; the track may warn on a later row once the condition fails. Needs no ego / calib / road.
    S16 (amendment 63, after S15, before S6) blocks a new onset whose predicted lateral trajectory stays outside the ego corridor on one
    side: X_now = ((x1+x2)/2 - cx) * H / (y2 - v0) (y2 <= v0 + 2 -> no block), lateral rate v from the box-centre shift over the last 1 s of
    the track's rows (lead or not; sum du * H / (mean y2 - v0) / sum dt, no pair -> no block), TTC = the row's gated ttc capped at 4.0 s
    (none / nan -> no block); X_c = X_now + v * TTC; block iff (X_now > hw and X_c > hw) or (X_now < -hw and X_c < -hw). Needs `calib`.
    """
    if variant not in ("base", "U1"):
        raise ValueError(f"mirror variant must be base or U1, got {variant!r}")
    if feed not in ("all", "det"):
        raise ValueError(f"feed must be all or det, got {feed!r}")
    tr = tr.reset_index(drop=True)
    n = len(tr)
    levels = np.zeros(n, int)
    ttcs = np.full(n, np.nan)
    num = lambda c, d=np.nan: pd.to_numeric(tr[c], errors="coerce").to_numpy(float) if c in tr else np.full(n, d)  # noqa: E731
    video, y1, y2 = num("video_ms"), num("y1"), num("y2")
    v2m, rng = num("v2m_m"), num("range_m")
    lead = np.nan_to_num(num("is_lead", 0.0)) == 1
    pred = np.nan_to_num(num("predicted", 0.0)) == 1
    tid = num("track_id")
    filt = TtcEkfH(params, u1_z if variant == "U1" else None, ettc_w if variant == "base" else None)
    fps = params["fps"]
    sup = suppress or {}
    unknown = [k for k in sup if k not in SUPPRESSORS]
    if unknown:
        raise ValueError(f"unknown suppressors {unknown}")
    ego = {}
    for s, col in EGO_COLS.items():
        if s in sup:
            if col not in tr:
                raise ValueError(f"suppressor {s} needs ego column {col!r} in tracks")
            ego[s] = pd.to_numeric(tr[col], errors="coerce").to_numpy(float)
    last_onset = -math.inf              # S6: time (s) of the last lead onset of any track, after suppression
    prev_lead: dict[int, int] = {}      # S4: final level of the previous lead row per track
    hist: dict[int, list] = {}          # S5: (t, rate, z) per track
    hist9: dict[int, list] = {}         # S9: (t, range_m, X) of all rows per track
    hist10: dict[int, list] = {}        # S10: (t, p_front, X) of all rows per track
    hist12: dict[int, list] = {}        # S12: (t, range_m, X) of all rows per track, 1 s window
    hist16: dict[int, list] = {}        # S16: (t, u = box-centre x, y2) of all rows per track, 1 s window
    hist13: dict[int, list] = {}        # S13: (t, range_m) of the mirrored rows per track
    run13: dict[int, int] = {}          # S13: consecutive lead rows with level >= 1 (after S2-S5) per track
    ega: list = []                      # S14: (t, ego_along_mps2) per video_ms frame, 1 s window
    divided_at = road_divided_fn(road) if "S12" in sup else None
    undivided_at = road_undivided_fn(road) if "S19j" in sup else None          # amendment 78
    if "S19j" in sup and road is None:
        raise ValueError("suppressor S19j needs road (road.csv)")
    need12 = "S12" in sup or "S17u" in sup or "S19j" in sup   # amendment 69a / 78: S17u / S19j reuse the S12 kinematic history
    road2_at = road2_fn(road2) if ("S17u" in sup or "S17s" in sup or "S19j" in sup) else None
    if ("S17u" in sup or "S17s" in sup or "S19j" in sup) and road2 is None:
        raise ValueError("suppressor S17u / S17s / S19j needs road2 (road2.csv of osm_context.py)")
    xfun = None
    cur_vm = [0]
    if fuse is not None:                # amendment 78 F78: inverse-variance fusion of the EKF rate with the N* rate, minus z x sigma
        fz, nmap = float(fuse["z"]), fuse["naive"]
        min_cl = float(params["min_closing_mps"])

        def xfun(tid_: int, r_o: float, s_o: float, z_: float):
            nv = nmap.get((cur_vm[0], tid_))
            if nv is None or s_o <= 0:
                return r_o
            r_n, s_n = nv
            w_o, w_n = 1.0 / (s_o * s_o), 1.0 / (s_n * s_n)
            r_f = (w_o * r_o + w_n * r_n) / (w_o + w_n)
            x = r_f - fz * math.sqrt(1.0 / (w_o + w_n))
            return 0.0 if x * z_ <= min_cl else x
    hist18: list = []                                   # amendment 69b: (t, ego_along_mps2) per video_ms frame
    if "S14" in sup and "ego_along_mps2" not in tr:
        raise ValueError("suppressor S14 needs ego column 'ego_along_mps2' in tracks")
    if "S9" in sup or "S10" in sup or need12 or "S16" in sup:
        name = "S9" if "S9" in sup else "S10" if "S10" in sup else "S12" if "S12" in sup else "S17u" if "S17u" in sup else \
            "S19j" if "S19j" in sup else "S16"
        if not calib or any(k not in calib for k in ("cx", "v0", "H")):
            raise ValueError(f"suppressor {name} needs a calibration {{cx, v0, H}}")
        for c in ("x1", "x2"):
            if c not in tr:
                raise ValueError(f"suppressor {name} needs column {c!r} in tracks")
        cx, v0, hh = float(calib["cx"]), float(calib["v0"]), float(calib["H"])
        x1, x2 = num("x1"), num("x2")
    if "S9" in sup:
        w9, min9 = sup["S9"]["win"], int(sup["S9"]["min_rows"])
    if "S10" in sup:
        if view_probs is None:
            raise ValueError("suppressor S10 needs view_probs (view_probs.csv frame)")
        if "cls" not in tr:
            raise ValueError("suppressor S10 needs column 'cls' in tracks")
        vp_map = view_prob_map(view_probs)
        cls_col = tr["cls"].to_numpy()
        w10, min10 = sup["S10"]["win"], int(sup["S10"]["min_rows"])
    groups = tr.assign(_vm=video).groupby("_vm", sort=True).indices
    if "S14" in sup or "S18" in sup:
        along = pd.to_numeric(tr["ego_along_mps2"], errors="coerce").to_numpy(float)
    first_seen: dict[int, float] = {}   # S15: time (s) of the first row of each track
    if camp is not None:                # amendment 67: CAMP 3-tiered inverse-TTC audible level (base variant)
        if camp not in CAMP_ARMS:
            raise ValueError(f"unknown camp arm {camp!r}; choose from {CAMP_ARMS}")
        if "ego_speed_mps" not in tr:
            raise ValueError("camp needs ego column 'ego_speed_mps' in tracks (--ego-dir)")
        vf_col = pd.to_numeric(tr["ego_speed_mps"], errors="coerce").to_numpy(float)
        camp_until: dict[int, float] = {}       # track -> audible armed until (s)
        camp_vl: dict[int, list] = {}           # C1: (t, VL) of the track, 1 s window
        camp_hold = float(params["kf"]["min_hold_s"])
    for vm in sorted(groups):
        if "S15" in sup:
            for i in groups[vm]:
                if np.isfinite(tid[i]):
                    first_seen.setdefault(int(tid[i]), float(vm) / 1000.0)
        if "S14" in sup:
            t14 = float(vm) / 1000.0
            ega.append((t14, float(np.nanmax(along[groups[vm]])) if np.isfinite(along[groups[vm]]).any() else math.nan))
            while ega and ega[0][0] < t14 - S14_WIN_S - _LOOM_EPS:
                ega.pop(0)
        if "S18" in sup:
            t18 = float(vm) / 1000.0
            a18 = along[groups[vm]]
            hist18.append((t18, float(np.nanmean(a18)) if np.isfinite(a18).any() else math.nan))
            while hist18 and hist18[0][0] < t18 - sup["S18"]["w"] - 0.2:
                hist18.pop(0)
        if "S9" in sup or "S10" in sup or need12 or "S16" in sup:
            t9 = float(vm) / 1000.0
            for i in groups[vm]:
                if not np.isfinite(tid[i]):
                    continue
                dy = y2[i] - v0
                xw = (((x1[i] + x2[i]) / 2 - cx) * hh / dy) if dy > 2 else np.nan
                if "S16" in sup:
                    h16 = hist16.setdefault(int(tid[i]), [])
                    h16.append((t9, (x1[i] + x2[i]) / 2, y2[i]))
                    while h16 and h16[0][0] < t9 - S16_WIN_S - _LOOM_EPS:
                        h16.pop(0)
                if "S9" in sup:
                    h9 = hist9.setdefault(int(tid[i]), [])
                    h9.append((t9, rng[i], xw))
                    while h9 and h9[0][0] < t9 - w9 - _LOOM_EPS:
                        h9.pop(0)
                if need12:
                    h12 = hist12.setdefault(int(tid[i]), [])
                    h12.append((t9, rng[i], xw))
                    while h12 and h12[0][0] < t9 - S12_WIN_S - _LOOM_EPS:
                        h12.pop(0)
                if "S10" in sup:
                    h10 = hist10.setdefault(int(tid[i]), [])
                    h10.append((t9, vp_map.get((int(round(float(vm))), int(tid[i])), np.nan), xw))
                    while h10 and h10[0][0] < t9 - w10 - _LOOM_EPS:
                        h10.pop(0)
        frame = int(round(float(vm) / 1000.0 * fps))   # round half-even, as Math.rint
        rows = [i for i in groups[vm] if np.isfinite(v2m[i]) and not (feed == "det" and pred[i])]
        cur_vm[0] = int(round(float(vm)))
        res = filt.update(frame, [(int(tid[i]), max(y2[i] - y1[i], 1.0), float(v2m[i])) for i in rows], xfun)
        for i, (ttc, lv, rate) in zip(rows, res):
            k = int(tid[i])
            if "S5" in sup:
                h = hist.setdefault(k, [])
                h.append((float(vm) / 1000.0, np.nan if rate is None else rate, float(v2m[i])))
                cut = float(vm) / 1000.0 - sup["S5"]["t_loom"] - _LOOM_EPS
                while h and h[0][0] < cut:
                    h.pop(0)
            if "S13" in sup:
                h13 = hist13.setdefault(k, [])
                h13.append((float(vm) / 1000.0, float(rng[i])))
                while h13 and h13[0][0] < float(vm) / 1000.0 - sup["S13"]["w"] - _LOOM_EPS:
                    h13.pop(0)
                if not lead[i]:
                    run13[k] = 0
            if lead[i]:
                lv, ttc = gate_lead(lv, ttc, None if math.isnan(rng[i]) else float(rng[i]))
                if camp is not None:
                    lv = _camp_level(lv, ttc, rate, float(v2m[i]), float(vf_col[i]), k, float(vm) / 1000.0, camp,
                                     camp_until, camp_vl, camp_hold)
                if "S13" in sup and lv < 1:
                    run13[k] = 0
                if sup and lv >= 1:
                    onset_free = prev_lead.get(k, 0) == 0
                    if "S2" in sup and not math.isnan(ego["S2"][i]) and ego["S2"][i] * 3.6 < sup["S2"]["v_min_kmh"]:
                        lv = 0
                    if lv >= 1 and "S3" in sup:
                        v = max((rate or 0.0) * float(v2m[i]), 0.0)
                        a_req = v * v / (2.0 * max(float(rng[i]) - sup["S3"]["d0"], 0.5))
                        if a_req < sup["S3"]["a_thr"]:
                            lv = 0
                    if lv >= 1 and "S4" in sup and onset_free and ego["S4"][i] <= -sup["S4"]["a_brake"]:   # NaN -> False
                        lv = 0
                    if lv >= 1 and "S5" in sup and not _loom_ok(hist[k], float(vm) / 1000.0, sup["S5"]["tau"], sup["S5"]["t_loom"]):
                        lv = 0
                    if "S13" in sup:
                        if lv < 1:
                            run13[k] = 0
                        else:
                            run13[k] = run13.get(k, 0) + 1
                            if prev_lead.get(k, 0) == 0 and not (       # a new onset needs k rows and a near median range (nan fails)
                                    run13[k] >= sup["S13"]["k"]
                                    and _s13_median_range(hist13[k], float(vm) / 1000.0, sup["S13"]["w"]) <= sup["S13"]["rmax"]):
                                lv = 0
                    if lv >= 1 and onset_free and "S9" in sup and _s9_block(
                            hist9[k], float(ego["S9"][i]), sup["S9"]["m"], sup["S9"]["hw"], min9):
                        lv = 0
                    if lv >= 1 and onset_free and "S10" in sup and cls_col[i] in FOUR_WHEEL and _s10_block(
                            hist10[k], sup["S10"]["p"], sup["S10"]["hw"], min10):
                        lv = 0
                    if lv >= 1 and onset_free and "S12" in sup and divided_at(float(vm)) and _s12_block(
                            hist12[k], float(ego["S12"][i]), sup["S12"]["m"]):
                        lv = 0
                    if lv >= 1 and onset_free and ("S17u" in sup or "S17s" in sup):    # amendment 69a
                        r2 = road2_at(float(vm))
                        if r2 is not None and "S17u" in sup and r2["two_way"] and r2["lanes"] >= sup["S17u"]["lanes"] and _s12_block(
                                hist12[k], float(ego["S17u"][i]), sup["S17u"]["m"]):
                            lv = 0
                        if lv >= 1 and r2 is not None and "S17s" in sup and 0 <= r2["dist_signal_ahead_m"] <= sup["S17s"]["d"] \
                                and math.isfinite(ego["S17s"][i]) and ego["S17s"][i] * 3.6 < sup["S17s"]["v"]:
                            lv = 0
                    if lv >= 1 and onset_free and "S19j" in sup and undivided_at(float(vm)):   # amendment 78
                        r2j = road2_at(float(vm))
                        jn = r2j["junction_ahead_m"] if r2j is not None else -1.0
                        if (jn < 0 or jn > sup["S19j"]["j"]) and _s12_block(hist12[k], float(ego["S19j"][i]), sup["S19j"]["m"]):
                            lv = 0
                    if lv >= 1 and onset_free and "S18" in sup and _s18_reacting(          # amendment 69b
                            hist18, float(vm) / 1000.0, sup["S18"]["w"], sup["S18"]["a"]):
                        lv = 0
                    if lv >= 1 and onset_free and "S14" in sup and ego["S14"][i] < S14_V_STOP_MPS and any(
                            np.isfinite(a_) for _, a_ in ega) and np.nanmax([a_ for _, a_ in ega]) < sup["S14"]["a"]:
                        lv = 0
                    if lv >= 1 and onset_free and "S15" in sup and np.isfinite(rng[i]) and rng[i] > sup["S15"]["z0"] \
                            and float(vm) / 1000.0 - first_seen[k] < sup["S15"]["a"]:
                        lv = 0
                    if lv >= 1 and onset_free and "S16" in sup and y2[i] > v0 + 2 and miss_block_local(
                            ((x1[i] + x2[i]) / 2 - cx) * hh / (y2[i] - v0), _v_lat16(hist16[k], hh, v0),
                            None if ttc is None else float(ttc), sup["S16"]["hw"]):
                        lv = 0
                    if lv >= 1 and onset_free:
                        t_now = float(vm) / 1000.0
                        if "S6" in sup and not math.isnan(ego["S6"][i]) and ego["S6"][i] * 3.6 < sup["S6"]["v_stop_kmh"]:
                            rep = sup["S6"]["rep_s"]
                            if rep <= 0 or t_now - last_onset <= rep:
                                lv = 0
                        if lv >= 1:
                            last_onset = t_now
                if sup:
                    prev_lead[k] = int(lv)
            levels[i] = lv
            ttcs[i] = np.nan if ttc is None else ttc
    return levels, ttcs


CAMP_ARMS = ("C0", "C1")
CAMP_VL_WIN_S = 1.0


def _camp_level(lv: int, ttc: float | None, rate: float | None, v2m: float, vf: float, k: int, t: float, arm: str,
                until: dict[int, float], vl_hist: dict[int, list], hold_s: float) -> int:
    """amendment 67: lead-row level with the CAMP imminent alert as the audible (level-2) condition.

    Only rows that pass the on40 gate (ttc kept by gate_lead) are evaluated: VL = max(0, VF - rate * v2m), aF = 0, aL = 0 (C0) or the
    least-squares slope of VL over the last 1 s of the track (C1, >= 3 points). An alert arms level 2 for hold_s; otherwise the level is
    min(hysteresis level, 1) (the TTC <= critical_s path to level 2 is replaced; level 1 unchanged)."""
    if ttc is not None and rate is not None and rate > 0 and math.isfinite(v2m) and math.isfinite(vf):
        vl = max(0.0, vf - rate * v2m)
        al = 0.0
        if arm == "C1":
            h = vl_hist.setdefault(k, [])
            h.append((t, vl))
            while h and h[0][0] < t - CAMP_VL_WIN_S - _LOOM_EPS:
                h.pop(0)
            if len(h) >= 3:
                ts = np.array([e[0] for e in h], float)
                vs = np.array([e[1] for e in h], float)
                tc = ts - ts.mean()
                den = float(np.dot(tc, tc))
                if den > 0:
                    al = float(np.dot(tc, vs - vs.mean()) / den)
        if camp_alert(v2m, vf, vl, 0.0, al)[0]:
            until[k] = t + hold_s
    if until.get(k, -math.inf) >= t - 1e-9:
        return 2
    return min(int(lv), 1)


def vru_range_gate(tr: pd.DataFrame, lv: np.ndarray, r_max: float) -> np.ndarray:
    """amendment 33 R2: level 0 on VRU rows whose range_m is missing or above r_max; other rows unchanged."""
    tr = tr.reset_index(drop=True)
    rng = pd.to_numeric(tr["range_m"], errors="coerce").to_numpy(float)
    vru = tr["cls"].isin(VRU).to_numpy()
    out = np.asarray(lv, int).copy()
    out[vru & ~(rng <= r_max)] = 0
    return out


def persist_levels(tr: pd.DataFrame, n_min: int = PERSIST_N) -> np.ndarray:
    """P_vru3: logged level, a VRU row kept only after >= n_min consecutive rows of its track with logged level >= 1."""
    tr = tr.reset_index(drop=True)
    lv = pd.to_numeric(tr["level"], errors="coerce").fillna(0).astype(int).to_numpy()
    out = lv.copy()
    vm = pd.to_numeric(tr["video_ms"], errors="coerce").to_numpy(float)
    cls, tid = tr["cls"].to_numpy(), tr["track_id"].to_numpy()
    run: dict = {}
    for i in np.argsort(vm, kind="stable"):
        run[tid[i]] = run.get(tid[i], 0) + 1 if lv[i] >= 1 else 0
        if cls[i] in VRU and run[tid[i]] < n_min:
            out[i] = 0
    return out


def _frac(x: np.ndarray) -> float | None:
    return float(np.mean(x)) if len(x) else None


def check_arrays(tr: pd.DataFrame, lv: np.ndarray, ttc: np.ndarray) -> dict:
    """Raw arrays of one run for mirror_check: mirror (lv, ttc) next to the logged ones."""
    n = len(tr)
    lead = np.nan_to_num(pd.to_numeric(tr["is_lead"], errors="coerce").to_numpy(float)) == 1 if "is_lead" in tr else np.zeros(n, bool)
    return {"lv": np.asarray(lv, int), "ttc": np.asarray(ttc, float), "lead": lead,
            "log_lv": pd.to_numeric(tr["level"], errors="coerce").fillna(0).astype(int).to_numpy(),
            "log_ttc": pd.to_numeric(tr["ttc_s"], errors="coerce").to_numpy(float)}


def mirror_metrics(a: dict) -> dict:
    same = a["lv"] == a["log_lv"]
    both = ~np.isnan(a["ttc"]) & ~np.isnan(a["log_ttc"])
    d = np.abs(a["ttc"] - a["log_ttc"])[both]
    return {"rows": int(len(same)), "level_agree": _frac(same), "lead_level_agree": _frac(same[a["lead"]]),
            "ttc_abs_diff_p50": float(np.percentile(d, 50)) if len(d) else None,
            "ttc_abs_diff_p99": float(np.percentile(d, 99)) if len(d) else None,
            "ttc_presence_agree": _frac(np.isnan(a["ttc"]) == np.isnan(a["log_ttc"]))}


def _write_run(d: Path, run: Path, tr: pd.DataFrame, variant: str, run_config_extra: dict | None = None) -> None:
    d.mkdir(parents=True, exist_ok=True)
    tr.to_csv(d / "tracks.csv", index=False)
    if (run / "headless.json").is_file():
        if run_config_extra:
            hj = json.loads((run / "headless.json").read_text(encoding="utf-8"))
            hj.setdefault("run_config", {}).update(run_config_extra)
            (d / "headless.json").write_text(json.dumps(hj), encoding="utf-8")
        else:
            shutil.copy(run / "headless.json", d / "headless.json")
    rj = json.loads((run / "run.json").read_text(encoding="utf-8"))
    rj.setdefault("settings", {}).setdefault("run_config", {})["lead"] = f"rep_{variant}"
    (d / "run.json").write_text(json.dumps(rj), encoding="utf-8")


def ego_csv_path(ego_dir: Path, run: Path) -> Path:
    """amendment 40: KITTI run (headless.json video kitti_<seq>.mp4) -> kitti_<seq>.csv; A73 (LaneTeach_<id> / T_<id> in the run name or video) -> a73_<id>.csv."""
    video = ""
    if (run / "headless.json").is_file():
        video = str(json.loads((run / "headless.json").read_text(encoding="utf-8")).get("video", ""))
    m = re.match(r"(kitti_[0-9A-Za-z]+)\.", Path(video).name)
    if m:
        return ego_dir / f"{m.group(1)}.csv"
    for text in (run.name, video):
        m = re.search(r"(?:LaneTeach_|(?<![0-9A-Za-z])T_)(\d{8}_\d{6}|[0-9A-Za-z]+)", text)   # A73 ids are YYYYMMDD_HHMMSS
        if m:
            return ego_dir / f"a73_{m.group(1)}.csv"
    for text in (run.name, video):     # comma2k19: c<3 digits>
        m = re.search(r"(?<![0-9A-Za-z])(c\d{3})(?!\d)", text)
        if m:
            return ego_dir / f"comma_{m.group(1)}.csv"
    raise ValueError(f"cannot map run {run.name!r} (video {video!r}) to an ego csv")


def attach_ego(tr: pd.DataFrame, ego: pd.DataFrame) -> pd.DataFrame:
    """Copy of `tr` with ego_speed_mps / ego_along_mps2 = nearest ego sample by video_ms (tolerance 150 ms, else NaN)."""
    ego = ego.assign(video_ms=pd.to_numeric(ego["video_ms"], errors="coerce")).dropna(subset=["video_ms"]).sort_values("video_ms")
    et = ego["video_ms"].to_numpy(float)
    vm = pd.to_numeric(tr["video_ms"], errors="coerce").to_numpy(float)
    out = tr.copy()
    if not len(et):
        out["ego_speed_mps"] = out["ego_along_mps2"] = np.nan
        return out
    j = np.clip(np.searchsorted(et, vm), 1, max(len(et) - 1, 1))
    lo = np.maximum(j - 1, 0)
    hi = np.minimum(j, len(et) - 1)
    idx = np.where(np.abs(et[lo] - vm) <= np.abs(et[hi] - vm), lo, hi)
    ok = np.isfinite(vm) & (np.abs(et[idx] - vm) <= EGO_TOL_MS)
    for col, src in (("ego_speed_mps", "speed_mps"), ("ego_along_mps2", "along_mps2")):
        vals = pd.to_numeric(ego[src], errors="coerce").to_numpy(float)[idx] if src in ego else np.full(len(vm), np.nan)
        out[col] = np.where(ok, vals, np.nan)
    return out


def segment_keys(run: Path) -> list[str]:
    """Calibration lookup keys of a run: its folder name, then the segment id as ego_csv_path finds it (kitti_<seq>, A73 id, c<3 digits>)."""
    video = ""
    if (run / "headless.json").is_file():
        video = str(json.loads((run / "headless.json").read_text(encoding="utf-8")).get("video", ""))
    keys = [run.name]
    m = re.match(r"(kitti_[0-9A-Za-z]+)\.", Path(video).name)
    if m:
        keys.append(m.group(1))
    for text in (run.name, video):
        m = re.search(r"(?:LaneTeach_|(?<![0-9A-Za-z])T_)(\d{8}_\d{6}|[0-9A-Za-z]+)", text)
        if m:
            keys.append(m.group(1))
        m = re.search(r"(?<![0-9A-Za-z])(c\d{3})(?!\d)", text)
        if m:
            keys.append(m.group(1))
    return keys


def resolve_calib(calib: dict | None, run: Path) -> dict:
    """amendment 49: one {cx, v0, H} object applies to every run; a map is matched by run folder name / segment id, then "default"."""
    if not calib:
        raise ValueError(f"S9 needs --calib (run {run.name})")
    if all(k in calib for k in ("cx", "v0", "H")):
        return calib
    for k in segment_keys(run) + ["default"]:
        if isinstance(calib.get(k), dict):
            return calib[k]
    raise ValueError(f"no calibration for run {run.name!r} (keys tried {segment_keys(run)} + 'default')")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--runs", type=Path, required=True, help="folder with the run folders (tracks.csv, headless.json, run.json)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--feed", choices=("all", "det"), default="all")
    ap.add_argument("--variants", default=",".join(VARIANTS), help="comma list of: " + ", ".join(VARIANTS))
    ap.add_argument("--u1-z", type=float, default=U1_Z, help="amendment 21: z of U1; the output folder is U1z<z>_<run> when z != 1.0")
    ap.add_argument("--sigma-e", type=float, default=None,
                    help="amendment 32 M4: override kf.sigma_e (box-height measurement std, px) of the EKF-h mirror for base / U1")
    ap.add_argument("--vru-range", type=float, default=None,
                    help="amendment 33 R2: a VRU row (pedestrian, rider, bicycle, motorcycle) warns only when range_m <= this (post-filter "
                         "on the base / U1 level)")
    ap.add_argument("--ego-dir", type=Path, default=None,
                    help="amendment 40: folder of ego csvs from ego_signals.py (kitti_<seq>.csv / a73_<id>.csv), needed by S2 and S4")
    ap.add_argument("--suppress", default=None,
                    help='amendment 40: optional onset suppressors on base / U1 lead rows, e.g. "S2:v_min_kmh=20;S3:a_thr=3,d0=2"; '
                         "S4:a_brake=B; S5:tau=T,t_loom=L; S6:v_stop_kmh=V,rep_s=R; S9:m=M,hw=HW[,win=1.0,min_rows=3] (needs --calib); S10:p=P,hw=HW[,win=1.0,min_rows=3] (needs --calib and --view-probs); "
                         "S12:m=M (needs --calib, --road-dir, --ego-dir); S13:k=K,w=W,rmax=R; S14:a=A (needs --ego-dir); S15:a=A,z0=Z0; "
                         "S16:hw=HW (needs --calib); order ... S14, S15, S16, S6. "
                         "Run folders get a suffix like _S2v20_S3a3d2")
    ap.add_argument("--calib", type=Path, default=None,
                    help='amendment 49: JSON {"cx","v0","H"} or a map {"<segment id | run folder>": {...}, "default": {...}}, needed by S9')
    ap.add_argument("--view-probs", type=Path, default=None,
                    help="amendment 58: folder with <run folder name>/view_probs.csv (video_ms, track_id, p_front) from scripts/phone/view_probs.py, needed by S10")
    ap.add_argument("--road-dir", type=Path, default=None,
                    help="amendment 59: folder with <run folder name>/road.csv (video_ms, divided, ...) from scripts/phone/osm_divided.py, needed by S12")
    ap.add_argument("--road2-dir", type=Path, default=None,
                    help="amendment 69a: folder with <run folder name>/road2.csv from scripts/phone/osm_context.py, needed by S17u / S17s")
    ap.add_argument("--ettc", type=float, default=None, metavar="W",
                    help="amendment 66a: enhanced TTC hysteresis input for the base variant, tau history window W seconds (default off)")
    ap.add_argument("--warn-s", type=float, default=None,
                    help="amendment 79: level-1 on threshold (s) of the EKF-h mirror; its off threshold scales as warn_off_s = warn_s x 3.2 / 2.7")
    ap.add_argument("--fuse-z", type=float, default=None,
                    help="amendment 78 F78: hysteresis input = inverse-variance fused EKF + N* rate minus z x sigma (needs --naive-dir)")
    ap.add_argument("--naive-dir", type=Path, default=None,
                    help="amendment 78: folder with <run folder name>/naive.csv (video_ms, track_id, naive_rate, naive_sigma) of ext78/naive_rates.py")
    ap.add_argument("--camp", choices=CAMP_ARMS, default=None,
                    help="amendment 67: CAMP 3-tiered inverse-TTC audible level for the base variant (needs --ego-dir; default off)")
    a = ap.parse_args(argv)
    if a.camp is not None and a.ego_dir is None:
        ap.error("--camp needs --ego-dir")
    if a.camp is not None and a.ettc is not None:
        ap.error("--camp and --ettc are separate amendments; give one")
    variants = [v.strip() for v in a.variants.split(",") if v.strip()]
    bad = [v for v in variants if v not in VARIANTS]
    if bad or not variants:
        ap.error(f"unknown variants {bad}; choose from {list(VARIANTS)}")
    sup = None
    if a.suppress is not None:
        try:
            sup = parse_suppress(a.suppress)
        except ValueError as e:
            ap.error(str(e))
        if a.ego_dir is None and any(s in sup for s in EGO_COLS):
            ap.error("--suppress with S2 or S4 needs --ego-dir")
        if "S9" in sup and a.calib is None:
            ap.error("--suppress with S9 needs --calib")
        if "S16" in sup and a.calib is None:
            ap.error("--suppress with S16 needs --calib")
        if "S12" in sup and (a.calib is None or a.road_dir is None):
            ap.error("--suppress with S12 needs --calib and --road-dir")
        if ("S17u" in sup or "S17s" in sup or "S19j" in sup) and a.road2_dir is None:
            ap.error("--suppress with S17u / S17s / S19j needs --road2-dir")
        if "S19j" in sup and (a.calib is None or a.road_dir is None):
            ap.error("--suppress with S19j needs --calib and --road-dir")
        if "S17u" in sup and a.calib is None:
            ap.error("--suppress with S17u needs --calib")
        if "S10" in sup and (a.calib is None or a.view_probs is None):
            ap.error("--suppress with S10 needs --calib and --view-probs")
    calib = json.loads(a.calib.read_text(encoding="utf-8")) if a.calib is not None else None
    suffix = suppress_suffix(sup)
    params = load_params()
    if a.sigma_e is not None:
        params = {**params, "kf": {**params["kf"], "sigma_e": a.sigma_e}}
    if a.warn_s is not None:                                       # amendment 79 operating curve
        params = {**params, "warn_s": a.warn_s,
                  "kf": {**params["kf"], "warn_off_s": a.warn_s * params["kf"]["warn_off_s"] / params["warn_s"]}}
    a.out.mkdir(parents=True, exist_ok=True)
    n, per_run, pooled = 0, {}, []
    for run in sorted(p for p in a.runs.iterdir() if (p / "tracks.csv").is_file()):
        tr = pd.read_csv(run / "tracks.csv")
        tr_c = tr
        if a.camp is not None:
            ego_path = ego_csv_path(a.ego_dir, run)
            if not ego_path.is_file():
                raise FileNotFoundError(f"ego file missing for run {run.name}: {ego_path}")
            tr_c = attach_ego(tr, pd.read_csv(ego_path))
        base_lv, base_ttc = mirror(tr_c, params, "base", a.feed, ettc_w=a.ettc, camp=a.camp)
        chk = check_arrays(tr, base_lv, base_ttc)
        per_run[run.name] = mirror_metrics(chk)
        pooled.append(chk)
        tr_m = tr_c
        if sup and a.ego_dir is not None and any(s in sup for s in EGO_COLS):
            ego_path = ego_csv_path(a.ego_dir, run)
            if not ego_path.is_file():
                raise FileNotFoundError(f"ego file missing for run {run.name}: {ego_path}")
            tr_m = attach_ego(tr, pd.read_csv(ego_path))
        run_calib = resolve_calib(calib, run) if sup and ("S9" in sup or "S10" in sup or "S12" in sup or "S16" in sup
                                                         or "S17u" in sup or "S19j" in sup) else None
        run_road2 = None
        if sup and ("S17u" in sup or "S17s" in sup or "S19j" in sup):    # amendment 69a / 78
            r2p = a.road2_dir / run.name / "road2.csv"
            if not r2p.is_file():
                raise FileNotFoundError(f"road2.csv missing for run {run.name}: {r2p}")
            run_road2 = pd.read_csv(r2p)
        run_road = None
        if sup and ("S12" in sup or "S19j" in sup):
            road_path = a.road_dir / run.name / "road.csv"
            if not road_path.is_file():
                raise FileNotFoundError(f"road.csv missing for run {run.name}: {road_path}")
            run_road = pd.read_csv(road_path)
        run_vp = None
        if sup and "S10" in sup:
            vp_path = a.view_probs / run.name / "view_probs.csv"
            if not vp_path.is_file():
                raise FileNotFoundError(f"view_probs missing for run {run.name}: {vp_path}")
            run_vp = pd.read_csv(vp_path)
        run_fuse = None
        if a.fuse_z is not None:                                   # amendment 78 F78
            if a.naive_dir is None:
                ap.error("--fuse-z needs --naive-dir")
            nv = pd.read_csv(a.naive_dir / run.name / "naive.csv").dropna(subset=["naive_rate", "naive_sigma"])
            run_fuse = {"z": a.fuse_z, "naive": {(int(round(m)), int(t)): (float(r), float(sg)) for m, t, r, sg in
                                                 zip(nv["video_ms"], nv["track_id"], nv["naive_rate"], nv["naive_sigma"]) if sg > 0}}
        for v in variants:
            if v == "P_vru3":
                out = tr.assign(level=persist_levels(tr))
            else:
                if sup or run_fuse is not None:
                    lv, ttc = mirror(tr_m, params, v, a.feed, a.u1_z, sup, run_calib, run_vp, run_road, road2=run_road2,
                                     ettc_w=a.ettc if v == "base" else None, camp=a.camp if v == "base" else None,
                                     fuse=run_fuse if v == "base" else None)
                else:
                    lv, ttc = (base_lv, base_ttc) if v == "base" else mirror(tr, params, "U1", a.feed, a.u1_z)
                if a.vru_range is not None:
                    lv = vru_range_gate(tr, lv, a.vru_range)
                out = tr.assign(level=lv, ttc_s=ttc)
            name = f"U1z{a.u1_z:g}" if (v == "U1" and a.u1_z != U1_Z) else v
            fsuf = f"_F{a.fuse_z:g}" if (a.fuse_z is not None and v == "base") else ""
            fsuf += f"_W{a.warn_s:g}" if a.warn_s is not None else ""
            _write_run(a.out / f"{name}_{run.name}{suffix}{fsuf}", run, out, name,
                       {"ettc_w": a.ettc} if (a.ettc is not None and v == "base")
                       else {"camp": a.camp} if (a.camp is not None and v == "base") else None)
            n += 1
    total = mirror_metrics({k: np.concatenate([c[k] for c in pooled]) for k in pooled[0]}) if pooled else mirror_metrics(
        {"lv": np.zeros(0, int), "ttc": np.zeros(0), "lead": np.zeros(0, bool), "log_lv": np.zeros(0, int), "log_ttc": np.zeros(0)})
    (a.out / "mirror_check.json").write_text(
        json.dumps({"feed": a.feed, "per_run": per_run, "total": total}, indent=1), encoding="utf-8")
    print(json.dumps({"runs_written": n, "mirror_check": total}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
