"""amendment 77: shadow NAIVE (N*) on the lead rows of a phone tracks.csv (app_fps_protocol_v1 amendment_77.shadow_naive).

N* = the amendment 74 NAIVE range / TTC / level computed on the lead the run already chose:
  range   RangeSizePrior.estimate(class, box h, fy = 2663.16 * W / 4000, bumper 1.6 m) (size_prior_v1.json), only for boxes that pass
          RangeLeadFilter.usableForRangeLead (h <= 0.6 H and y2 >= 0.40 H); box h in float32 as DetBox.h
  history one (t_ns, range) sample per detector frame (lead row predicted == 0) whose lead has a range; at most 120 samples; never cleared
          when the lead changes (AdasPipeline with ttc_gate off and lead_debounce off)
  ttc     TtcEstimator.ttc(history, t_ns) on every lead frame (lead_debounce_replay.ttc_estimate)
  level   warningLevel(ttc, 2.7, 1.5), no hysteresis, no gate, no S12

  python scripts/ext77/naive_shadow.py --tracks <run>/tracks.csv --out <csv>
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phone"))
from lead_debounce_replay import ttc_estimate  # noqa: E402

PRIOR_PATH = ROOT / "apps" / "android" / "app" / "src" / "proto" / "assets" / "size_prior_v1.json"
REF_FY, REF_WIDTH = 2663.16, 4000.0
BUMPER_M = 1.6
MAX_HEIGHT_FRAC, MIN_BOTTOM_FRAC = np.float32(0.6), np.float32(0.40)
HIST_MAX = 120
WARN_S, CRITICAL_S = 2.7, 1.5
ALIASES = {"pedestrian": "person", "rider": "person"}


def load_prior(path: Path = PRIOR_PATH) -> dict[str, tuple[float, float]]:
    """RangeSizePrior.fromJson: {class: (height_m, sigma_m)} for positive values."""
    cls = json.loads(Path(path).read_text(encoding="utf-8"))["classes"]
    out = {}
    for name, o in cls.items():
        h, s = o.get("height_m"), o.get("sigma_m")
        if h is None or s is None or not (h > 0 and s > 0):
            continue
        out[name] = (float(h), float(s))
    return out


def fy_for_width(w: int) -> float:
    return REF_FY * (w / REF_WIDTH)


def usable(y1: float, y2: float, frame_h: int) -> bool:
    """RangeLeadFilter.usableForRangeLead in float32 (DetBox fields are Float)."""
    if frame_h <= 0:
        return False
    y1f, y2f = np.float32(y1), np.float32(y2)
    if (y2f - y1f) > MAX_HEIGHT_FRAC * np.float32(frame_h):
        return False
    if y2f < MIN_BOTTOM_FRAC * np.float32(frame_h):
        return False
    return True


def estimate(prior: dict, cls: str, y1: float, y2: float, fy: float, bumper_m: float = BUMPER_M) -> float | None:
    """RangeSizePrior.estimate (range only): fy * height / box_h - bumper, floored at 0; None if h <= 1 px or unknown class."""
    h = float(np.float32(y2) - np.float32(y1))
    if h <= 1.0:
        return None
    p = prior.get(ALIASES.get(cls, cls)) or prior.get(cls)
    if p is None:
        return None
    return max(fy * p[0] / h - bumper_m, 0.0)


TYPE_LABELS_FOR_CLASS = {"car": {"low", "tall", "pickup", "minibus_van"}, "truck": {"work_van", "heavy_truck"}}
MIN_TYPE_BOX_PX = 48.0
EDGE_PX = 2.0


def load_type_prior(path: Path = PRIOR_PATH) -> dict[str, tuple[float, float]]:
    vt = json.loads(Path(path).read_text(encoding="utf-8")).get("vehicle_types") or {}
    return {k: (float(o["height_m"]), float(o["sigma_m"])) for k, o in vt.items()
            if o.get("height_m") is not None and o.get("sigma_m") is not None and o["height_m"] > 0 and o["sigma_m"] > 0}


def estimate_with_type(prior: dict, types: dict, cls: str, box: tuple, fy: float, label, conf, img_w: int, img_h: int,
                       bumper_m: float = BUMPER_M) -> float | None:
    """RangeSizePrior.estimateWithType (range only): class height blended with the vehicle-type height by the type confidence when the
    label is allowed for the class, known, 0 <= conf <= 1, box h >= 48 px and the box does not touch the image edge (2 px)."""
    x1, y1, x2, y2 = (float(np.float32(v)) for v in box)
    h = float(np.float32(box[3]) - np.float32(box[1]))
    if h <= 1.0:
        return None
    p = prior.get(ALIASES.get(cls, cls)) or prior.get(cls)
    if p is None:
        return None
    ok = (isinstance(label, str) and label in TYPE_LABELS_FOR_CLASS.get(cls, set()) and label in types
          and conf is not None and math.isfinite(conf) and 0.0 <= conf <= 1.0 and h >= MIN_TYPE_BOX_PX
          and not (x1 <= EDGE_PX or y1 <= EDGE_PX or x2 >= img_w - EDGE_PX or y2 >= img_h - EDGE_PX))
    hm = conf * types[label][0] + (1.0 - conf) * p[0] if ok else p[0]
    return max(fy * hm / h - bumper_m, 0.0)


def warning_level(ttc: float | None) -> int:
    if ttc is None or math.isnan(ttc):
        return 0
    return 2 if ttc <= CRITICAL_S else 1 if ttc <= WARN_S else 0


def vt_map(metrics: pd.DataFrame | None) -> dict[int, tuple]:
    """{t_ns: (vt_label, vt_conf)} of the frames where the vehicle-type voter returned a decision (metrics.csv)."""
    if metrics is None or "vt_label" not in metrics:
        return {}
    m = metrics.dropna(subset=["vt_label"])
    return {int(t): (str(lb), float(c)) for t, lb, c in zip(m["t_ns"], m["vt_label"], pd.to_numeric(m["vt_conf"], errors="coerce"))}


def shadow(tracks: pd.DataFrame, frame_w: int = 1920, frame_h: int = 1080, prior: dict | None = None,
           bumper_m: float = BUMPER_M, metrics: pd.DataFrame | None = None, types: dict | None = None) -> pd.DataFrame:
    """One row per lead row (in t_ns order): t_ns, video_ms, track_id, naive_range_m (the sample of this row, nan on predicted rows
    or unusable boxes), naive_ttc_s, naive_level. `metrics` (metrics.csv of the run) gives the vehicle-type decision of a detector
    frame (AdasPipeline: the lead range is estimateWithType when the voter decided, else the class prior)."""
    prior = prior or load_prior()
    types = load_type_prior() if types is None else types
    vts = vt_map(metrics)
    fy = fy_for_width(frame_w)
    lead = tracks[pd.to_numeric(tracks["is_lead"], errors="coerce") == 1].sort_values("t_ns", kind="stable")
    hist: deque = deque(maxlen=HIST_MAX)
    hpx: deque = deque(maxlen=HIST_MAX)     # amendment 78: box height of each history sample (for the N* rate sigma)
    rows = []
    for r in lead.itertuples(index=False):
        rng = None
        if int(r.predicted) == 0 and usable(r.y1, r.y2, frame_h):
            vt = vts.get(int(r.t_ns))
            if vt is None:
                rng = estimate(prior, str(r.cls), r.y1, r.y2, fy, bumper_m)
            else:
                rng = estimate_with_type(prior, types, str(r.cls), (r.x1, r.y1, r.x2, r.y2), fy, vt[0], vt[1], frame_w, frame_h,
                                         bumper_m)
        if rng is not None:
            hist.append((int(r.t_ns), rng))
            hpx.append(float(np.float32(r.y2) - np.float32(r.y1)))
        ttc = ttc_estimate(list(hist), int(r.t_ns))
        # amendment 78: span of the TtcEstimator window (newest - the sample it compares with) and the newest sample's box height
        dt = h_new = np.nan
        if len(hist) >= 2:
            cutoff = int(r.t_ns) - int(0.5 * 1e9)
            old = next((s for s in hist if s[0] <= cutoff), hist[0])
            dt, h_new = (hist[-1][0] - old[0]) / 1e9, hpx[-1]
        rows.append((int(r.t_ns), r.video_ms, int(r.track_id), np.nan if rng is None else rng,
                     np.nan if ttc is None else ttc, warning_level(ttc), dt, h_new))
    return pd.DataFrame(rows, columns=["t_ns", "video_ms", "track_id", "naive_range_m", "naive_ttc_s", "naive_level", "naive_dt_s",
                                       "naive_h_px"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--tracks", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--w", type=int, default=1920)
    ap.add_argument("--h", type=int, default=1080)
    a = ap.parse_args(argv)
    met = a.tracks.parent / "metrics.csv"
    shadow(pd.read_csv(a.tracks), a.w, a.h, metrics=pd.read_csv(met) if met.is_file() else None).to_csv(a.out, index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
