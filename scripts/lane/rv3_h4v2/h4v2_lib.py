"""Pure helpers for Town06 H4 v2 route probing, gates, and decision assembly.

No CARLA import. Used by route_probe.py / make_protocol.py / eval_h4v2.py and unit tests.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

ONBOARD_CAMERA = {
    "width": 1640,
    "height": 590,
    "fov_deg": 90.0,
    "x": 1.5,
    "y": 0.0,
    "z": 1.6,
    "pitch": -5.0,
}
VEHICLE_Z_LIFT_M = 0.2
STATIONS_M = (5.0, 25.0, 45.0)
MIN_LENGTH_M = 60.0
MIN_YAW_CHANGE_45M_DEG = 30.0
MIN_ROAD_FRAC = 0.9
MIN_ROADLINE_PIXELS = 500
ROAD_TAG = 1
ROADLINE_TAG = 24
TIGHT_R_M = 30.0
MEDIUM_R_M = 75.0
WEATHERS = ("ClearNoon", "WetCloudySunset")
FROZEN_MODELS = {
    "marking": "C13 (do_marking_v6_20261003/marking_v6_selection_v6.json, CARLA)",
    "crossing": "FT1r4 profile",
}
GATES = {
    "label": {"coverage": 0.90},
    "marking": {"coverage": 0.90, "type_accuracy": 0.95},
    "crossing": {"coverage": 0.90, "f1": 0.90, "stay_fp": 0.05},
}
MIXED_NOT_VERIFIABLE = (
    "mixed (BrokenSolid/SolidBroken) and BrokenBroken markings remain NOT VERIFIABLE IN CARLA"
)


def yaw_delta_deg(yaw_a: float, yaw_b: float) -> float:
    return abs((yaw_b - yaw_a + 180.0) % 360.0 - 180.0)


def approx_radius_m(yaw_change_45m_deg: float, arc_m: float = 45.0) -> float:
    if yaw_change_45m_deg <= 0.0:
        return float("inf")
    return arc_m / math.radians(yaw_change_45m_deg)


def passes_geometry(
    length_m: float,
    yaw_change_45m_deg: float,
    *,
    min_length_m: float = MIN_LENGTH_M,
    min_yaw_deg: float = MIN_YAW_CHANGE_45M_DEG,
) -> bool:
    return length_m >= min_length_m and yaw_change_45m_deg >= min_yaw_deg


def filter_curve_candidates(
    rows: Sequence[Mapping[str, Any]],
    *,
    min_length_m: float = MIN_LENGTH_M,
    min_yaw_deg: float = MIN_YAW_CHANGE_45M_DEG,
) -> list[dict[str, Any]]:
    """Keep driving-lane rows with length/yaw thresholds; attach radius_m_approx."""
    out: list[dict[str, Any]] = []
    for row in rows:
        length_m = float(row["length_m"])
        yaw = float(row["yaw_change_45m_deg"])
        if not passes_geometry(length_m, yaw, min_length_m=min_length_m, min_yaw_deg=min_yaw_deg):
            continue
        item = dict(row)
        item["radius_m_approx"] = round(approx_radius_m(yaw), 1)
        out.append(item)
    return out


def road_frac_bottom_third(tags, road_tag: int = ROAD_TAG) -> float:
    """tags: 2D array of semantic CityObjectLabel ids."""
    h = int(tags.shape[0])
    if h == 0:
        return 0.0
    bottom = tags[(2 * h) // 3 :, :]
    if bottom.size == 0:
        return 0.0
    return float((bottom == road_tag).mean())


def roadline_pixels_lower_half(tags, roadline_tag: int = ROADLINE_TAG) -> int:
    h = int(tags.shape[0])
    if h == 0:
        return 0
    lower = tags[h // 2 :, :]
    return int((lower == roadline_tag).sum())


def station_passes(
    road_frac: float,
    roadline_pixels: int,
    *,
    min_frac: float = MIN_ROAD_FRAC,
    min_roadline: int = MIN_ROADLINE_PIXELS,
) -> bool:
    return road_frac >= min_frac and roadline_pixels >= min_roadline


def candidate_passes_all_stations(stations: Sequence[Mapping[str, Any]]) -> bool:
    if not stations:
        return False
    return all(
        station_passes(float(s["road_frac_bottom_third"]), int(s["roadline_pixels_lower_half"]))
        for s in stations
    )

def marking_preference(left: str, right: str) -> int:
    pair = (str(left), str(right))
    if pair == ("Broken", "Broken"):
        return 2
    if pair in (("Broken", "Solid"), ("Solid", "Broken")):
        return 1
    return 0


def radius_bucket(radius_m: float) -> str:
    if radius_m < TIGHT_R_M:
        return "tight"
    if radius_m < MEDIUM_R_M:
        return "medium"
    return "gentle"


def choose_routes(
    candidates: Sequence[Mapping[str, Any]],
    *,
    max_roads: int = 3,
) -> list[dict[str, Any]]:
    """Pick <= max_roads roads (tight / medium / gentle), one lane each."""
    eligible: list[dict[str, Any]] = []
    for c in candidates:
        item = dict(c)
        stations = item.get("stations") or []
        ok = bool(item.get("pass_mesh"))
        if not ok and stations:
            ok = candidate_passes_all_stations(stations)
        if not ok:
            continue
        if "radius_m_approx" not in item:
            item["radius_m_approx"] = round(approx_radius_m(float(item["yaw_change_45m_deg"])), 1)
        item["_pref"] = marking_preference(item.get("left", ""), item.get("right", ""))
        item["_bucket"] = radius_bucket(float(item["radius_m_approx"]))
        eligible.append(item)
    by_road: dict[int, dict[str, Any]] = {}
    for item in sorted(
        eligible,
        key=lambda x: (-x["_pref"], float(x["radius_m_approx"]), int(x["road_id"]), int(x["lane_id"])),
    ):
        rid = int(item["road_id"])
        if rid not in by_road:
            by_road[rid] = item
    buckets: dict[str, list[dict[str, Any]]] = {"tight": [], "medium": [], "gentle": []}
    for item in by_road.values():
        buckets[item["_bucket"]].append(item)
    for b in buckets:
        buckets[b].sort(key=lambda x: (float(x["radius_m_approx"]), int(x["road_id"])))
    picked: list[dict[str, Any]] = []
    used_roads: set[int] = set()
    for name in ("tight", "medium", "gentle"):
        for item in buckets[name]:
            rid = int(item["road_id"])
            if rid in used_roads:
                continue
            clean = {k: v for k, v in item.items() if not str(k).startswith("_")}
            clean["curve_class"] = name
            picked.append(clean)
            used_roads.add(rid)
            break
        if len(picked) >= max_roads:
            break
    return picked[:max_roads]


def verifiable_marking_types(chosen: Sequence[Mapping[str, Any]]) -> list[str]:
    types: set[str] = set()
    for c in chosen:
        for side in ("left", "right"):
            t = str(c.get(side, "") or "")
            if t and t not in ("None", "Other"):
                types.add(t)
    types.discard("BrokenSolid")
    types.discard("SolidBroken")
    types.discard("BrokenBroken")
    return sorted(types)

def evaluate_label_gate(
    coverage: float, *, threshold: float = GATES["label"]["coverage"]
) -> dict[str, Any]:
    ok = coverage >= threshold
    return {"pass": ok, "coverage": coverage, "threshold": threshold}


def evaluate_marking_gate(
    coverage: float,
    type_accuracy: float,
    *,
    cov_th: float = GATES["marking"]["coverage"],
    acc_th: float = GATES["marking"]["type_accuracy"],
) -> dict[str, Any]:
    ok = coverage >= cov_th and type_accuracy >= acc_th
    return {
        "pass": ok,
        "coverage": coverage,
        "type_accuracy": type_accuracy,
        "thresholds": {"coverage": cov_th, "type_accuracy": acc_th},
    }


def evaluate_crossing_gate(
    coverage: float,
    f1: float,
    stay_fp: float,
    *,
    cov_th: float = GATES["crossing"]["coverage"],
    f1_th: float = GATES["crossing"]["f1"],
    stay_fp_th: float = GATES["crossing"]["stay_fp"],
) -> dict[str, Any]:
    ok = coverage >= cov_th and f1 >= f1_th and stay_fp <= stay_fp_th
    return {
        "pass": ok,
        "coverage": coverage,
        "f1": f1,
        "stay_fp": stay_fp,
        "thresholds": {"coverage": cov_th, "f1": f1_th, "stay_fp": stay_fp_th},
    }


def _route_key(name: str) -> str:
    return name if name.startswith("route=") else f"route={name}"

def assemble_decision(
    *,
    routes: Sequence[Mapping[str, Any]],
    label_by_weather: Mapping[str, Mapping[str, Any]],
    marking_strata: Mapping[str, Mapping[str, Any]],
    crossing_strata: Mapping[str, Mapping[str, Any]],
    created_utc: str,
    probe_path: str | None = None,
) -> dict[str, Any]:
    """Build decision_h4v2.json with per-route results; tight curve separately."""
    per_route: dict[str, Any] = {}
    tight: dict[str, Any] = {}
    all_pass = True
    label_all = {w: evaluate_label_gate(float(m["coverage"])) for w, m in label_by_weather.items()}
    if not all(v["pass"] for v in label_all.values()):
        all_pass = False
    marking_all_raw = marking_strata.get("all", {})
    marking_all = evaluate_marking_gate(
        float(marking_all_raw.get("coverage", 0.0)),
        float(marking_all_raw.get("type_accuracy", 0.0)),
    )
    if not marking_all["pass"]:
        all_pass = False
    crossing_all_raw = crossing_strata.get("all", {})
    crossing_all = evaluate_crossing_gate(
        float(crossing_all_raw.get("coverage", 0.0)),
        float(crossing_all_raw.get("f1", 0.0)),
        float(crossing_all_raw.get("stay_fp_rate", crossing_all_raw.get("stay_fp", 1.0))),
    )
    if not crossing_all["pass"]:
        all_pass = False
    for r in routes:
        name = str(r.get("name") or f"t6road{r[road_id]}")
        key = _route_key(name)
        mk = marking_strata.get(key, marking_strata.get(name, {}))
        cx = crossing_strata.get(key, crossing_strata.get(name, {}))
        mk_gate = evaluate_marking_gate(float(mk.get("coverage", 0.0)), float(mk.get("type_accuracy", 0.0)))
        cx_gate = evaluate_crossing_gate(
            float(cx.get("coverage", 0.0)),
            float(cx.get("f1", 0.0)),
            float(cx.get("stay_fp_rate", cx.get("stay_fp", 1.0))),
        )
        if not (mk_gate["pass"] and cx_gate["pass"]):
            all_pass = False
        entry = {
            "road_id": r.get("road_id"),
            "lane_id": r.get("lane_id"),
            "curve_class": r.get("curve_class") or radius_bucket(float(r.get("radius_m_approx", 1e9))),
            "radius_m_approx": r.get("radius_m_approx"),
            "marking": mk_gate,
            "crossing": cx_gate,
        }
        per_route[name] = entry
        if entry["curve_class"] == "tight":
            tight[name] = entry
    status = "GO" if all_pass else "NO-GO"
    return {
        "schema": "quan-lane-rv3-decision-h4v2",
        "goal": "H4v2",
        "created_utc": created_utc,
        "decision": status,
        "mixed_markings": {"status": "NOT_VERIFIABLE", "reason": MIXED_NOT_VERIFIABLE},
        "gates": {"label": label_all, "marking_all": marking_all, "crossing_all": crossing_all},
        "per_route": per_route,
        "tight_curve": tight,
        "probe": probe_path,
        "frozen_models": dict(FROZEN_MODELS),
        "one_shot": True,
    }

def build_protocol_draft(probe: Mapping[str, Any], *, date: str) -> dict[str, Any]:
    chosen = list(probe.get("chosen") or probe.get("picked") or [])
    types = verifiable_marking_types(chosen)
    return {
        "schema": "quan-lane-rv3-h4v2-protocol-draft",
        "status": "draft_before_Town06_frame_is_rendered",
        "date": date,
        "map": probe.get("map") or "Town06",
        "routes": chosen,
        "route_source": "route_probe_town06_v2.json",
        "weathers": list(WEATHERS),
        "frozen_models": dict(FROZEN_MODELS),
        "gates": {
            "label": "coverage >= 0.90",
            "marking": "coverage >= 0.90, type accuracy >= 0.95",
            "crossing": "coverage >= 0.90, F1 >= 0.90, stay FP <= 0.05",
        },
        "gate_thresholds": GATES,
        "verifiable_marking_types": types,
        "not_verifiable": MIXED_NOT_VERIFIABLE,
        "one_shot": True,
        "stations_m": list(STATIONS_M),
        "mesh_gate": {
            "road_frac_bottom_third_min": MIN_ROAD_FRAC,
            "roadline_pixels_lower_half_min": MIN_ROADLINE_PIXELS,
            "stations_m": list(STATIONS_M),
        },
        "capture_mount": dict(ONBOARD_CAMERA),
    }


def summarize_metrics(
    *,
    routes: Sequence[Mapping[str, Any]],
    label_by_weather: Mapping[str, Mapping[str, Any]],
    marking_strata: Mapping[str, Mapping[str, Any]],
    crossing_strata: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    return {
        "schema": "quan-lane-rv3-h4v2-metrics",
        "label": dict(label_by_weather),
        "marking": dict(marking_strata),
        "crossing": dict(crossing_strata),
        "routes": [
            {
                "name": str(r.get("name") or f"t6road{r[road_id]}"),
                "road_id": r.get("road_id"),
                "lane_id": r.get("lane_id"),
                "curve_class": r.get("curve_class") or radius_bucket(float(r.get("radius_m_approx", 1e9))),
                "radius_m_approx": r.get("radius_m_approx"),
            }
            for r in routes
        ],
    }
