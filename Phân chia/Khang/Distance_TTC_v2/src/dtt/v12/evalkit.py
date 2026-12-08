"""v12 part C helpers for the locked evaluation (scripts/120): acceptance rule, paired cluster bootstrap on per-row differences,
TTC metrics on a generic table, ByteTrack on cached detections, per-track TTC filters with real frame times.

Everything here is pure / deterministic given its inputs. No dataset is read."""

import math

import numpy as np
import pandas as pd

from ..ttc_kf import ScaleEKF
from ..ttc_multi import MultiCueEKF, r_of_logtau
from ..v11 import baselines as B
from ..v11.ttc_depth import HybridEKF, meas_sigma

N_BOOT_DEFAULT, SEED_DEFAULT = 2000, 17
MID_DT_S = 0.1  # B5: MiD is the |ln scale change| error per 0.1 s (KITTI 10 Hz convention) on every dataset, units comparable


# ------------------------------------------------------------------ acceptance rule (protocols/protocol_v12.json)
def decide(kitti_hi, nusc_hi, margin) -> dict:
    """Mechanical rule. kitti_hi / nusc_hi = upper CI95 bound of the paired delta (new - base, negative = better); None = not available.
    ADOPTED iff kitti_hi < 0 and nusc_hi < margin. Labels:
      accuracy      kitti_hi < 0 and nusc_hi < 0
      non-inferior  kitti_hi < 0 and 0 <= nusc_hi < margin
      repetition    kitti_hi < 0 and nusc_hi >= margin
      no KITTI gain kitti_hi >= 0
      not scored    either bound missing / NaN"""
    ok = lambda v: v is not None and v == v  # noqa: E731
    if not ok(kitti_hi) or not ok(nusc_hi):
        return dict(label="not scored", adopted=None)
    if not kitti_hi < 0:
        return dict(label="no KITTI gain", adopted=False)
    if nusc_hi < 0:
        return dict(label="accuracy", adopted=True)
    if nusc_hi < margin:
        return dict(label="non-inferior", adopted=True)
    return dict(label="repetition", adopted=False)


# ------------------------------------------------------------------ bootstrap on per-row values
def mean_ci(v, clusters, n_boot=N_BOOT_DEFAULT, seed=SEED_DEFAULT) -> dict:
    """{est, lo, hi, n, n_clusters}: mean of v with a percentile CI95 from resampling whole clusters (same resampler as dtt.v11.baselines)."""
    v = np.asarray(v, float)
    sums, cnts = B._cluster_sums(v[:, None], clusters)
    est = sums.sum() / cnts.sum()
    boot = B._boot_means(sums, cnts, n_boot, seed)[:, 0]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(
        est=float(est),
        lo=float(lo),
        hi=float(hi),
        n=int(len(v)),
        n_clusters=int(len(cnts)),
    )


# ------------------------------------------------------------------ TTC metrics on a generic table
def mid_values(r_raw, ttc, dt=MID_DT_S):
    """|ln(1 - dt r) - ln(1 - dt / TTC_gt)| x 1e4 (v8 convention, raw rate)."""
    r, g = np.asarray(r_raw, float), np.asarray(ttc, float)
    return np.abs(np.log(1 - dt * r) - np.log(1 - dt / g)) * 1e4


def scored_mask(df, max_ttc, dt=MID_DT_S, rcol="r_raw"):
    """rows with an approaching GT TTC in (dt, max_ttc] AND a finite raw rate with r dt < 0.95 (v8 population)."""
    return (
        (df.ttc > dt) & (df.ttc <= max_ttc) & df[rcol].notna() & (df[rcol] * dt < 0.95)
    )


def ttc_summary(
    df,
    max_ttc,
    edges=(0, 3, 6, 20),
    dt=MID_DT_S,
    n_boot=N_BOOT_DEFAULT,
    seed=SEED_DEFAULT,
) -> dict:
    """df columns: ttc (GT, s), r_raw, cl (cluster id). MiD mean [CI95 over clusters], median, RTE median, coverage, bins.
    coverage = scored rows / rows with approaching GT TTC in (dt, max_ttc]. Bins use every approaching row (no max_ttc cut) with a finite estimate."""
    pop = (df.ttc > dt) & (df.ttc <= max_ttc)
    a = df[scored_mask(df, max_ttc, dt)]
    mid = mid_values(a.r_raw, a.ttc, dt)
    out = dict(
        n=int(len(a)),
        n_gt_rows=int(pop.sum()),
        coverage=float(len(a) / max(int(pop.sum()), 1)),
        mid=mean_ci(mid, a.cl.to_numpy(), n_boot, seed) if len(a) else None,
        mid_median=float(np.median(mid)) if len(a) else None,
    )
    b = df[(df.ttc > dt) & df.r_raw.notna() & (df.r_raw * dt < 0.95)]
    est = (1 / b.r_raw.where(b.r_raw > 1e-6)).fillna(1e3).clip(upper=1e3)
    rte = np.abs(est - b.ttc) / b.ttc * 100
    bm = mid_values(b.r_raw, b.ttc, dt)
    out["rte_median_pct"] = float(np.median(rte)) if len(b) else None
    out["bins"] = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = ((b.ttc > lo) & (b.ttc <= hi)).to_numpy()
        if m.sum():
            out["bins"][f"{lo}-{hi}"] = dict(
                n=int(m.sum()),
                mid_mean=float(bm[m].mean()),
                rte_median_pct=float(rte[m].median()),
            )
    return out


def paired_mid(
    a, b, key, max_ttc, dt=MID_DT_S, n_boot=N_BOOT_DEFAULT, seed=SEED_DEFAULT
) -> dict:
    """Paired MiD delta (a - b) on rows where both methods have a finite scored estimate, bootstrap over clusters (column cl).
    a, b: tables with columns key + [ttc, r_raw, cl]."""
    j = a.merge(b[key + ["r_raw"]], on=key, suffixes=("_a", "_b"))
    j = j[
        (j.ttc > dt)
        & (j.ttc <= max_ttc)
        & j.r_raw_a.notna()
        & j.r_raw_b.notna()
        & (j.r_raw_a * dt < 0.95)
        & (j.r_raw_b * dt < 0.95)
    ]
    if not len(j):
        return dict(
            est=float("nan"), lo=float("nan"), hi=float("nan"), n=0, n_clusters=0
        )
    d = mid_values(j.r_raw_a, j.ttc, dt) - mid_values(j.r_raw_b, j.ttc, dt)
    return mean_ci(d, j.cl.to_numpy(), n_boot, seed)


# ------------------------------------------------------------------ ByteTrack on cached detections
class _Dets:
    """Minimal ultralytics `Boxes`-like container (numpy): conf, cls, xywh; supports len() and boolean / index masking."""

    def __init__(self, xyxy, conf, cls):
        self.xyxy = np.asarray(xyxy, float).reshape(-1, 4)
        self.conf = np.asarray(conf, float)
        self.cls = np.asarray(cls, float)

    @property
    def xywh(self):
        x = self.xyxy
        return np.column_stack(
            [
                (x[:, 0] + x[:, 2]) / 2,
                (x[:, 1] + x[:, 3]) / 2,
                x[:, 2] - x[:, 0],
                x[:, 3] - x[:, 1],
            ]
        )

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, i):
        return _Dets(self.xyxy[i], self.conf[i], self.cls[i])


def make_bytetracker():
    """ultralytics BYTETracker with the bytetrack.yaml of the installed ultralytics (the tracker ADAS_Pipeline_v1 uses via
    model.track(tracker='bytetrack.yaml')); this ultralytics version has no frame_rate argument (track_buffer = 30 frames)."""
    import yaml
    from pathlib import Path

    import ultralytics
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import IterableSimpleNamespace

    cfgp = Path(ultralytics.__file__).parent / "cfg" / "trackers" / "bytetrack.yaml"
    args = IterableSimpleNamespace(**yaml.safe_load(cfgp.read_text(encoding="utf-8")))
    return BYTETracker(args)


def track_frames(frames):
    """frames: list (time order) of (key, xyxy (n,4), conf (n,), cls_id (n,)) of ONE scene. Returns DataFrame
    key, fidx, id, x1, y1, x2, y2, conf, cls_id for every tracked (confirmed) detection. Fresh tracker per call (per scene)."""
    from ultralytics.trackers.byte_tracker import STrack

    STrack.reset_id()
    tr = make_bytetracker()
    rows = []
    for fi, (key, xyxy, conf, cls) in enumerate(frames):
        d = _Dets(xyxy, conf, cls)
        out = tr.update(d, np.zeros((8, 8, 3), np.uint8))
        for o in (
            np.asarray(out).reshape(-1, np.asarray(out).shape[-1]) if len(out) else []
        ):
            x1, y1, x2, y2, tid, sc, c = o[:7]
            rows.append((key, fi, int(tid), x1, y1, x2, y2, float(sc), int(c)))
    return pd.DataFrame(
        rows, columns=["key", "fidx", "id", "x1", "y1", "x2", "y2", "conf", "cls_id"]
    )


class WindowLSt:
    """LS-N slope of ln h over the last N consecutive frames with the REAL frame times (nuScenes images are 0.05 / 0.10 s apart);
    same formula as dtt.ttc_kf.WindowLS (rate moved to the last frame under constant closing speed)."""

    def __init__(self, window: int):
        self.n, self.hist = window, []

    def step(self, frame: int, h: float, t: float):
        self.hist = [x for x in self.hist if x[0] > frame - self.n] + [(frame, t, math.log(h))]
        if len(self.hist) < self.n or self.hist[-1][0] - self.hist[0][0] != self.n - 1:
            return None
        tt = np.array([x[1] for x in self.hist])
        y = np.array([x[2] for x in self.hist])
        tt = tt - tt.mean()
        den = float(np.sum(tt**2))
        if den <= 0:
            return None
        s = float(np.sum(tt * (y - y.mean())) / den)
        half = (self.hist[-1][1] - self.hist[0][1]) / 2
        return s / (1 - s * half) if s * half < 0.9 else s


# ------------------------------------------------------------------ per-track TTC filters with real frame times
def run_track_methods(
    g, specs, ekf_p, fy, priors, cues, min_age, fps_nominal, gate_cue
):
    """One track. g: rows sorted by time with columns t (s), fidx, x1..y2, cls, and optional logz, sig (depth for 'hybrid').
    specs: {name: dict(kind in box_ratio | ls | ekf | multi | hybrid, ...)}; cues: {cue_name: {(fidx, k): (logtau, sd)}} (k = frame gap).
    Returns {name: array of raw 1/TTC per row (NaN = no estimate)}. dt of a cue pair = real time between the two frames."""
    n = len(g)
    out = {m: np.full(n, np.nan) for m in specs}
    st = {m: None for m in specs}
    prev = {}  # fidx -> (t, h)
    t_of = dict(zip(g.fidx.to_numpy(), g.t.to_numpy()))
    for i, r in enumerate(g.itertuples()):
        h, w = max(r.y2 - r.y1, 1.0), max(r.x2 - r.x1, 1.0)
        z = fy * priors.get(r.cls, 1.6) / h
        for m, sp in specs.items():
            kind = sp["kind"]
            if kind == "box_ratio":
                p = prev.get(r.fidx - 1)
                if p is not None and r.t > p[0]:
                    out[m][i] = r_of_logtau(math.log(p[1] / h), 1, r.t - p[0])
            elif kind == "ls":
                st[m] = st[m] or WindowLSt(sp["n"])
                v = st[m].step(int(r.fidx), h, r.t)
                out[m][i] = np.nan if v is None else v
            else:
                if st[m] is None:
                    st[m] = {
                        "ekf": ScaleEKF,
                        "multi": lambda p: MultiCueEKF(p, gate_cue),
                        "hybrid": HybridEKF,
                    }[kind](sp["p"] if "p" in sp else ekf_p)
                if kind == "ekf":
                    o = st[m].step(r.t, w, h, z, True)
                elif kind == "multi":
                    cl = []
                    for cs in sp.get("cues", [sp]):
                        for k in cs["gaps"]:
                            c = cues[cs["cue"]].get((int(r.fidx), k))
                            t0 = t_of.get(int(r.fidx) - k)
                            if (
                                c is None
                                or t0 is None
                                or not (np.isfinite(c[0]) and np.isfinite(c[1]))
                            ):
                                continue
                            sd = float(
                                np.hypot(
                                    float(c[1]) * cs["sigma_scale"], cs["sigma_floor"]
                                )
                            )
                            cl.append((1, float(c[0]), sd, float(r.t - t0)))
                    o = st[m].step(r.t, w, h, z, True, cl)
                else:  # hybrid
                    sg = meas_sigma(r.sig, sp["kappa"], sp["floor"])
                    o = st[m].step(r.t, w, h, z, True, r.logz, sg)
                out[m][i] = o["r"] if o["age"] >= min_age else np.nan
        prev[int(r.fidx)] = (r.t, h)
    return out
