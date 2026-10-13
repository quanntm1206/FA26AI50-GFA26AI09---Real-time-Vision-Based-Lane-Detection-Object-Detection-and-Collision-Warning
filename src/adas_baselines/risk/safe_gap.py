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
