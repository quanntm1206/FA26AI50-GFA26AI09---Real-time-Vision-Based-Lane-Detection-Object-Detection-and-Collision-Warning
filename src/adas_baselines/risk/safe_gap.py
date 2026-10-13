"""Safe-gap rule evaluation for offline research analysis (not a vehicle safety system)."""
from __future__ import annotations

import bisect
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RULE_PATH = REPO_ROOT / "configs" / "risk" / "safe_gap_rule_v1.json"
SCHEMA_V1 = "quan-safe-gap-rule-v1"
SCHEMA_V2 = "quan-safe-gap-rule-v2"
ALLOWED_SCHEMAS = {SCHEMA_V1, SCHEMA_V2}
NOTE = "offline research analysis; not a real-vehicle safety system"
G = 9.81


def load_rule(path: str | Path | None = None) -> dict:
    p = Path(path) if path is not None else DEFAULT_RULE_PATH
    with p.open(encoding="utf-8") as f:
        rule = json.load(f)
    schema = rule.get("schema")
    if schema not in ALLOWED_SCHEMAS:
        raise ValueError(
            f"unexpected schema {schema!r}; expected one of {sorted(ALLOWED_SCHEMAS)}"
        )
    return rule


def _bad_speed(speed_mps: float | None) -> bool:
    if speed_mps is None:
        return True
    try:
        v = float(speed_mps)
    except (TypeError, ValueError):
        return True
    return math.isnan(v) or v < 0.0


def required_gap_m(
    speed_mps: float | None,
    rule: dict,
    adverse: bool = False,
    condition: str | None = None,
) -> tuple[float | None, str, list[str]]:
    if _bad_speed(speed_mps):
        return None, "none", ["NO_SPEED"]

    v = float(speed_mps)
    v_kmh = v * 3.6
    reasons: list[str] = []

    if v_kmh < 60.0:
        seconds = float(rule["below_60_rule"]["seconds"])
        gap = seconds * v
        rule_id = "time_headway_2s"
    elif abs(v_kmh - 60.0) < 1e-9:
        gap = float(rule["table_kmh_m"][0][2])
        rule_id = "vn_tt38_2024_art11"
    elif v_kmh > 120.0:
        gap = float(rule["above_120"]["gap_m"])
        rule_id = "vn_tt38_2024_art11"
        reasons.append(str(rule["above_120"]["reason_code"]))
    else:
        gap = None
        for lo, hi, g in rule["table_kmh_m"][1:]:
            if float(lo) < v_kmh <= float(hi):
                gap = float(g)
                break
        if gap is None:
            raise ValueError(f"speed {v_kmh} km/h not covered by table")
        rule_id = "vn_tt38_2024_art11"

    policy = rule.get("adverse_policy")
    applies_to = (policy or {}).get("applies_to") or []
    adverse_active = bool(adverse) or (condition is not None and condition in applies_to)

    if adverse_active and rule.get("schema") == SCHEMA_V2 and policy is not None:
        factor = float(policy["factor"])
        gap = factor * gap
        reasons.append(str(rule["adverse_conditions_reason_code"]))
        reasons.append("ADVERSE_POLICY_X2")
        rule_id = f"{rule_id}+adverse_x2"
    elif adverse_active:
        reasons.append(str(rule["adverse_conditions_reason_code"]))
    return gap, rule_id, reasons


@dataclass(frozen=True)
class SpeedSample:
    t_ms: float
    speed_mps: float
    sigma_mps: float | None


class SpeedSeries:
    def __init__(self, samples: list[SpeedSample]):
        self.samples = list(samples)
        self._t_ms = [s.t_ms for s in self.samples]

    @classmethod
    def from_gps_csv(cls, path: str | Path) -> SpeedSeries:
        samples: list[SpeedSample] = []
        with Path(path).open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                t_raw = row.get("video_ms", "")
                s_raw = row.get("speed_mps", "")
                if t_raw is None or t_raw == "" or s_raw is None or s_raw == "":
                    continue
                try:
                    t_ms = float(t_raw)
                    speed = float(s_raw)
                except ValueError:
                    continue
                sigma_raw = row.get("speed_acc_mps", "")
                sigma: float | None
                if sigma_raw is None or sigma_raw == "":
                    sigma = None
                else:
                    try:
                        sigma = float(sigma_raw)
                    except ValueError:
                        sigma = None
                samples.append(SpeedSample(t_ms=t_ms, speed_mps=speed, sigma_mps=sigma))
        samples.sort(key=lambda s: s.t_ms)
        return cls(samples)

    def at(
        self,
        t_ms: float,
        max_gap_ms: float = 1500.0,
        max_sigma_mps: float = 1.0,
    ) -> tuple[float, float | None] | None:
        if not self.samples:
            return None
        times = self._t_ms
        i = bisect.bisect_left(times, t_ms)
        if i < len(times) and abs(times[i] - t_ms) < 1e-9:
            s = self.samples[i]
            if s.sigma_mps is not None and s.sigma_mps > max_sigma_mps:
                return None
            return s.speed_mps, s.sigma_mps
        if i > 0 and abs(times[i - 1] - t_ms) < 1e-9:
            s = self.samples[i - 1]
            if s.sigma_mps is not None and s.sigma_mps > max_sigma_mps:
                return None
            return s.speed_mps, s.sigma_mps

        if t_ms < times[0] or t_ms > times[-1]:
            return None

        if i <= 0 or i >= len(times):
            return None
        a = self.samples[i - 1]
        b = self.samples[i]
        gap = b.t_ms - a.t_ms
        if gap > max_gap_ms or gap <= 0:
            return None
        w = (t_ms - a.t_ms) / gap
        speed = a.speed_mps + w * (b.speed_mps - a.speed_mps)
        sigmas = [x for x in (a.sigma_mps, b.sigma_mps) if x is not None]
        sigma = max(sigmas) if sigmas else None
        if sigma is not None and sigma > max_sigma_mps:
            return None
        return speed, sigma


def select_lead(records: list[dict], t_ns: int, stale_ms: float = 300.0) -> dict | None:
    best: dict | None = None
    best_range: float | None = None
    for rec in records:
        lane = rec.get("lane_relation") or {}
        if lane.get("relation") != "SAME_LANE":
            continue
        fused = rec.get("fused") or {}
        if fused.get("stale") is not False:
            continue
        rng = fused.get("range_longitudinal_m")
        try:
            rng_f = float(rng)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(rng_f) or rng_f <= 0:
            continue
        try:
            ts = int(rec["timestamp_ns"])
        except (KeyError, TypeError, ValueError):
            continue
        age_ms = (t_ns - ts) / 1e6
        if not (0.0 <= age_ms <= stale_ms):
            continue
        if best_range is None or rng_f < best_range:
            best = rec
            best_range = rng_f
    return best

def _corridor_center_y(coeffs: list[float], x_m: float) -> float:
    c0, c1, c2 = float(coeffs[0]), float(coeffs[1]), float(coeffs[2])
    return c0 + c1 * x_m + c2 * x_m * x_m


def select_lead_corridor(
    records: list[dict],
    corridor_frame: dict | None,
    t_ns: int,
    stale_ms: float = 300.0,
    max_range_m: float = 80.0,
) -> tuple[dict | None, list[str]]:
    if corridor_frame is None:
        return None, ["NO_CORRIDOR"]
    corridor = corridor_frame.get("corridor")
    if corridor is None:
        return None, ["NO_CORRIDOR"]

    reasons: list[str] = ["LEAD_BY_CORRIDOR"]
    source = corridor.get("source")
    if source == "virtual":
        reasons.append("CORRIDOR_VIRTUAL")
    elif source == "held":
        reasons.append("CORRIDOR_HELD")
    reject = corridor.get("reject_reason")
    if reject is not None and reject != "":
        reasons.append(f"CORRIDOR_REJECT_{reject}")

    try:
        width_m = float(corridor["width_m"])
        coeffs = list(corridor["centerline_coeffs"])
        if len(coeffs) < 3:
            return None, reasons + ["NO_LEAD_IN_CORRIDOR"]
    except (KeyError, TypeError, ValueError):
        return None, reasons + ["NO_LEAD_IN_CORRIDOR"]

    half_w = width_m / 2.0
    best: dict | None = None
    best_range: float | None = None
    for rec in records:
        fused = rec.get("fused") or {}
        if fused.get("stale") is not False:
            continue
        rng = fused.get("range_longitudinal_m")
        lat = fused.get("range_lateral_m")
        try:
            rng_f = float(rng)
            lat_f = float(lat)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(rng_f) or not math.isfinite(lat_f):
            continue
        if not (0.0 < rng_f <= max_range_m):
            continue
        try:
            ts = int(rec["timestamp_ns"])
        except (KeyError, TypeError, ValueError):
            continue
        age_ms = (t_ns - ts) / 1e6
        if not (0.0 <= age_ms <= stale_ms):
            continue
        y = _corridor_center_y(coeffs, rng_f)
        if abs(lat_f - y) > half_w:
            continue
        if best_range is None or rng_f < best_range:
            best = rec
            best_range = rng_f

    if best is None:
        return None, reasons + ["NO_LEAD_IN_CORRIDOR"]
    return best, reasons


def select_lead_hybrid(
    records: list[dict],
    corridor_frame: dict | None,
    t_ns: int,
    stale_ms: float = 300.0,
    max_range_m: float = 80.0,
) -> tuple[dict | None, list[str]]:
    """SAME_LANE lead first; else corridor over OUTSIDE_COVERAGE/UNKNOWN only."""
    lane_lead = select_lead(records, t_ns, stale_ms=stale_ms)
    if lane_lead is not None:
        return lane_lead, ["LEAD_BY_LANE_RELATION"]
    fallback_records = []
    for rec in records:
        lane = rec.get("lane_relation") or {}
        if lane.get("relation") in ("OUTSIDE_COVERAGE", "UNKNOWN"):
            fallback_records.append(rec)
    lead, reasons = select_lead_corridor(
        fallback_records, corridor_frame, t_ns, stale_ms=stale_ms, max_range_m=max_range_m,
    )
    return lead, reasons + ["LEAD_BY_CORRIDOR_FALLBACK"]

def _ego_boundary_lanes(
    lane_frame: dict | None,
    min_lane_conf: float,
) -> tuple[list | None, list | None]:
    if lane_frame is None:
        return None, None
    left = None
    right = None
    left_conf = -1.0
    right_conf = -1.0
    for lane in lane_frame.get("lanes") or []:
        side = lane.get("ego_side")
        try:
            conf = float(lane.get("confidence", 0.0))
        except (TypeError, ValueError):
            continue
        if conf < min_lane_conf:
            continue
        pts = lane.get("points_px") or []
        if len(pts) < 2:
            continue
        if side == "ego_left" and conf >= left_conf:
            left, left_conf = pts, conf
        elif side == "ego_right" and conf >= right_conf:
            right, right_conf = pts, conf
    return left, right


def _boundary_x_at_y(
    points_px: list,
    y: float,
    image_h: float,
) -> tuple[float | None, str | None]:
    """Interpolate/extrapolate boundary x at image y. Returns (x, reject_reason)."""
    pts: list[tuple[float, float]] = []
    for p in points_px:
        try:
            pts.append((float(p[0]), float(p[1])))
        except (TypeError, ValueError, IndexError):
            continue
    if len(pts) < 2:
        return None, None
    y_min = min(p[1] for p in pts)
    y_max = max(p[1] for p in pts)
    if y < y_min:
        max_ext = 0.15 * float(image_h)
        if (y_min - y) > max_ext:
            return None, "ABOVE_LANE_EXTENT"
        # extrapolate with the two TOP-most points (polylines are not guaranteed bottom-to-top ordered)
        ordered = sorted(pts, key=lambda p: p[1])
        p_a, p_b = ordered[1], ordered[0]
        dy = p_b[1] - p_a[1]
        if abs(dy) < 1e-12:
            return p_b[0], None
        t = (y - p_a[1]) / dy
        return p_a[0] + t * (p_b[0] - p_a[0]), None
    ordered = sorted(pts, key=lambda p: p[1])
    if y > y_max:
        # below the lowest lane point (very near lead): extrapolate with the two bottom-most points
        p_a, p_b = ordered[-2], ordered[-1]
        dy = p_b[1] - p_a[1]
        if abs(dy) < 1e-12:
            return p_b[0], None
        t = (y - p_a[1]) / dy
        return p_a[0] + t * (p_b[0] - p_a[0]), None
    for i in range(len(ordered) - 1):
        x0, y0 = ordered[i]
        x1, y1 = ordered[i + 1]
        if y0 <= y <= y1:
            if abs(y1 - y0) < 1e-12:
                return x0, None
            t = (y - y0) / (y1 - y0)
            return x0 + t * (x1 - x0), None
    return None, None


def _ground_point_px(det: dict) -> tuple[float, float] | None:
    cp = det.get("contact_point_px")
    if cp is not None:
        try:
            return float(cp[0]), float(cp[1])
        except (TypeError, ValueError, IndexError):
            pass
    bbox = det.get("bbox_xyxy_px") or det.get("bbox")
    if bbox is None:
        return None
    try:
        x0, y0, x1, y1 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    except (TypeError, ValueError, IndexError):
        return None
    return 0.5 * (x0 + x1), y1


def _detection_by_track_id(track_frame: dict | None, track_id) -> dict | None:
    if track_frame is None or track_id is None:
        return None
    tid = str(track_id)
    for det in track_frame.get("detections") or []:
        if str(det.get("track_id")) == tid:
            return det
    return None


def _image_height(lane_frame: dict | None, track_frame: dict | None) -> float:
    for fr in (lane_frame, track_frame):
        if fr is None:
            continue
        wh = fr.get("image_wh")
        if wh is not None:
            try:
                return float(wh[1])
            except (TypeError, ValueError, IndexError):
                pass
    return 720.0


def _record_range_m(rec: dict) -> float | None:
    fused = rec.get("fused") or {}
    rng = fused.get("range_longitudinal_m")
    try:
        rng_f = float(rng)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(rng_f):
        return None
    return rng_f


def _lane_relation_unavailable(records: list[dict]) -> bool:
    """True when no record exposes a concrete lane relation (e.g. all UNKNOWN)."""
    for rec in records:
        rel = (rec.get("lane_relation") or {}).get("relation")
        if rel not in (None, "", "UNKNOWN"):
            return False
    return True


def select_lead_image_lane(
    records: list[dict],
    track_frame: dict | None,
    lane_frame: dict | None,
    t_ns: int,
    stale_ms: float = 300.0,
    max_range_m: float = 80.0,
    min_lane_conf: float = 0.3,
    margin_frac: float = 0.0,
) -> tuple[dict | None, list[str]]:
    left_pts, right_pts = _ego_boundary_lanes(lane_frame, min_lane_conf)
    if left_pts is None or right_pts is None:
        return None, ["NO_EGO_LANE_IMAGE"]

    image_h = _image_height(lane_frame, track_frame)
    reasons: list[str] = []
    best: dict | None = None
    best_range: float | None = None

    for rec in records:
        fused = rec.get("fused") or {}
        if fused.get("stale") is not False:
            continue
        rng_f = _record_range_m(rec)
        if rng_f is None or not (0.0 < rng_f <= max_range_m):
            continue
        try:
            ts = int(rec["timestamp_ns"])
        except (KeyError, TypeError, ValueError):
            continue
        age_ms = (t_ns - ts) / 1e6
        if not (0.0 <= age_ms <= stale_ms):
            continue
        det = _detection_by_track_id(track_frame, rec.get("track_id"))
        if det is None:
            continue
        gp = _ground_point_px(det)
        if gp is None:
            continue
        x, y = gp
        x_left, rej_l = _boundary_x_at_y(left_pts, y, image_h)
        x_right, rej_r = _boundary_x_at_y(right_pts, y, image_h)
        if rej_l == "ABOVE_LANE_EXTENT" or rej_r == "ABOVE_LANE_EXTENT":
            if "ABOVE_LANE_EXTENT" not in reasons:
                reasons.append("ABOVE_LANE_EXTENT")
            continue
        if x_left is None or x_right is None:
            continue
        # ensure left <= right in image x
        lo, hi = (x_left, x_right) if x_left <= x_right else (x_right, x_left)
        width = hi - lo
        m = float(margin_frac) * width
        if not (lo - m <= x <= hi + m):
            continue
        if best_range is None or rng_f < best_range:
            best = rec
            best_range = rng_f

    if best is None:
        return None, reasons + ["NO_LEAD_IN_IMAGE_LANE"]
    return best, ["LEAD_BY_IMAGE_LANE"]


def select_lead_hybrid_img(
    records: list[dict],
    corridor_frame: dict | None,
    track_frame: dict | None,
    lane_frame: dict | None,
    t_ns: int,
    stale_ms: float = 300.0,
    max_range_m: float = 80.0,
    corridor_max_m: float = 40.0,
    margin_frac: float = 0.0,
    min_lane_conf: float = 0.3,
) -> tuple[dict | None, list[str]]:
    """SAME_LANE → corridor (≤ corridor_max_m) → image-lane; nearer of 2/3 wins."""
    lane_lead = select_lead(records, t_ns, stale_ms=stale_ms)
    if lane_lead is not None:
        return lane_lead, ["LEAD_BY_LANE_RELATION", "LEAD_BY_HYBRID_IMG"]

    fallback_records = []
    for rec in records:
        lane = rec.get("lane_relation") or {}
        if lane.get("relation") in ("OUTSIDE_COVERAGE", "UNKNOWN"):
            fallback_records.append(rec)
    corr_lead, corr_reasons = select_lead_corridor(
        fallback_records,
        corridor_frame,
        t_ns,
        stale_ms=stale_ms,
        max_range_m=corridor_max_m,
    )
    corr_reasons = list(corr_reasons) + ["LEAD_BY_CORRIDOR_FALLBACK"]

    if corridor_frame is None or _lane_relation_unavailable(records):
        img_pool = list(records)
    else:
        img_pool = [
            rec for rec in records
            if (rec.get("lane_relation") or {}).get("relation") in ("OUTSIDE_COVERAGE", "UNKNOWN")
        ]
    img_lead, img_reasons = select_lead_image_lane(
        img_pool,
        track_frame,
        lane_frame,
        t_ns,
        stale_ms=stale_ms,
        max_range_m=max_range_m,
        min_lane_conf=min_lane_conf,
        margin_frac=margin_frac,
    )
    img_reasons = list(img_reasons)

    chosen: dict | None = None
    chosen_range: float | None = None
    if corr_lead is not None:
        chosen = corr_lead
        chosen_range = _record_range_m(corr_lead)
    if img_lead is not None:
        img_rng = _record_range_m(img_lead)
        if chosen is None or (
            img_rng is not None and (chosen_range is None or img_rng < chosen_range)
        ):
            chosen = img_lead
            chosen_range = img_rng

    return chosen, corr_reasons + img_reasons + ["LEAD_BY_HYBRID_IMG"]



def visibility_check(
    speed_mps: float,
    visible_range_m: float,
    rule: dict,
    wet: bool,
) -> dict:
    if rule.get("schema") != SCHEMA_V2 or "visibility_check" not in rule:
        raise ValueError("visibility_check not configured for this rule schema")
    cfg = rule["visibility_check"]
    v = float(speed_mps)
    t_r = float(cfg["t_r_s"])
    mu = float(cfg["mu_wet"] if wet else cfg["mu_dry"])
    stopping = v * t_r + (v * v) / (2.0 * mu * G)
    ok = stopping <= float(visible_range_m)
    reasons: list[str] = []
    if not ok:
        reasons.append("SPEED_TOO_HIGH_FOR_VISIBILITY")
    return {
        "stopping_distance_m": stopping,
        "ok": ok,
        "reason_codes": reasons,
    }

def assess(
    range_m: float | None,
    range_sigma_m: float | None,
    speed_mps: float | None,
    speed_sigma_mps: float | None,
    rule: dict,
    adverse: bool = False,
    k: float = 2.0,
    condition: str | None = None,
) -> dict:
    if _bad_speed(speed_mps):
        return {
            "state": "UNKNOWN",
            "required_gap_m": None,
            "required_gap_lo_m": None,
            "required_gap_hi_m": None,
            "range_m": range_m,
            "margin_m": None,
            "rule_id": "none",
            "reason_codes": ["NO_SPEED"],
            "note": NOTE,
        }

    v = float(speed_mps)
    sv = 0.0 if speed_sigma_mps is None else float(speed_sigma_mps)
    req, rule_id, reasons = required_gap_m(v, rule, adverse=adverse, condition=condition)
    lo_speed = max(v - k * sv, 0.0)
    hi_speed = v + k * sv
    req_lo, _, _ = required_gap_m(lo_speed, rule, adverse=adverse, condition=condition)
    req_hi, _, _ = required_gap_m(hi_speed, rule, adverse=adverse, condition=condition)

    if range_m is None or (isinstance(range_m, float) and math.isnan(range_m)):
        return {
            "state": "UNKNOWN",
            "required_gap_m": req,
            "required_gap_lo_m": req_lo,
            "required_gap_hi_m": req_hi,
            "range_m": None,
            "margin_m": None,
            "rule_id": rule_id,
            "reason_codes": list(dict.fromkeys([*reasons, "NO_LEAD_RANGE"])),
            "note": NOTE,
        }

    r = float(range_m)
    sr = 0.0 if range_sigma_m is None else float(range_sigma_m)
    assert req is not None and req_lo is not None and req_hi is not None

    if r + k * sr < req_lo:
        state = "TOO_CLOSE"
    elif r - k * sr >= req_hi:
        state = "SAFE"
    else:
        state = "UNCERTAIN"

    return {
        "state": state,
        "required_gap_m": req,
        "required_gap_lo_m": req_lo,
        "required_gap_hi_m": req_hi,
        "range_m": r,
        "margin_m": r - req,
        "rule_id": rule_id,
        "reason_codes": reasons,
        "note": NOTE,
    }


def _optional_float(value) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


class LeadHold:
    """Sticky lead: keep last selected track_id briefly when the selector finds nothing."""

    def __init__(
        self,
        hold_s: float = 2.0,
        release_relations: tuple[str, ...] = ("ADJACENT",),
        max_lateral_jump_m: float = 1.5,
        max_range_jump_frac: float = 0.3,
    ):
        self.hold_s = float(hold_s)
        self.release_relations = tuple(release_relations)
        self.max_lateral_jump_m = float(max_lateral_jump_m)
        self.max_range_jump_frac = float(max_range_jump_frac)
        self.reset()

    def reset(self) -> None:
        self._track_id = None
        self._last_selected_t_ns: int | None = None
        self._range_m: float | None = None
        self._lateral_m: float | None = None

    def _geometry(self, rec: dict) -> tuple[float | None, float | None]:
        fused = rec.get("fused") or {}
        return (
            _optional_float(fused.get("range_longitudinal_m")),
            _optional_float(fused.get("range_lateral_m")),
        )

    def _remember_selected(self, rec: dict, t_ns: int) -> None:
        self._track_id = rec.get("track_id")
        self._last_selected_t_ns = int(t_ns)
        self._range_m, self._lateral_m = self._geometry(rec)

    def _update_remembered_geometry(self, rec: dict) -> None:
        rng, lat = self._geometry(rec)
        if rng is not None:
            self._range_m = rng
        if lat is not None:
            self._lateral_m = lat

    def _find_held(self, records: list[dict]) -> dict | None:
        if self._track_id is None:
            return None
        tid = str(self._track_id)
        for rec in records:
            if str(rec.get("track_id")) == tid:
                return rec
        return None

    def update(
        self,
        selected: dict | None,
        records: list[dict],
        t_ns: int,
    ) -> tuple[dict | None, list[str]]:
        if selected is not None:
            self._remember_selected(selected, t_ns)
            return selected, ["LEAD_SELECTED"]

        if self._track_id is None or self._last_selected_t_ns is None:
            return None, []

        held = self._find_held(records)
        if held is None:
            self.reset()
            return None, ["LEAD_RELEASED_MISSING"]

        fused = held.get("fused") or {}
        if fused.get("stale") is not False:
            self.reset()
            return None, ["LEAD_RELEASED_STALE"]

        age_s = (int(t_ns) - int(self._last_selected_t_ns)) / 1e9
        if age_s > self.hold_s:
            self.reset()
            return None, ["LEAD_RELEASED_HOLD_EXPIRED"]

        relation = (held.get("lane_relation") or {}).get("relation")
        if relation in self.release_relations:
            self.reset()
            return None, [f"LEAD_RELEASED_{relation}"]

        cur_rng, cur_lat = self._geometry(held)
        if (
            cur_lat is not None
            and self._lateral_m is not None
            and abs(cur_lat - self._lateral_m) > self.max_lateral_jump_m
        ):
            self.reset()
            return None, ["LEAD_RELEASED_LATERAL_JUMP"]

        if (
            cur_rng is not None
            and self._range_m is not None
            and abs(self._range_m) > 0.0
            and abs(cur_rng - self._range_m) / abs(self._range_m) > self.max_range_jump_frac
        ):
            self.reset()
            return None, ["LEAD_RELEASED_RANGE_JUMP"]

        self._update_remembered_geometry(held)
        return held, ["LEAD_HELD"]
