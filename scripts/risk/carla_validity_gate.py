"""Pure-GT validity gate for FCW capture sets (runs before any runtime).

Reads frames.jsonl + capture_report.json (and optional protocol for expected
targets). Marks episodes INVALID when GT control / placement / contact checks
fail. Set verdict: SET_OK if invalid_fraction <= 10 %, else SET_TECH_FAIL.

  python scripts/risk/carla_validity_gate.py --capture <dir> [--protocol <json>] [--out <json>]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

_FCW = Path(__file__).resolve().with_name("carla_fcw_capture.py")
_spec = importlib.util.spec_from_file_location("carla_fcw_capture", _FCW)
_fcw = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("carla_fcw_capture", _fcw)
_spec.loader.exec_module(_fcw)

overlap_lateral_offset_m = _fcw.overlap_lateral_offset_m
ped_impact_lateral_m = _fcw.ped_impact_lateral_m

CRASH_GAP_M = 0.5
MAX_INVALID_FRACTION = 0.10
SPEED_TOL_KMH = 1.0
EGO_LATERAL_TOL_M = 0.1
LEAD_LATERAL_TOL_M = 0.2
CCRB_HEADWAY_TOL_M = 0.5
CCRB_DECEL_TOL = 0.3
PED_START_LAT_TOL_M = 0.1
PED_IMPACT_LAT_TOL_M = 0.3
TTC_LO_S = 1.0
TTC_HI_S = 4.0


def load_frames_by_episode(capture_dir: Path) -> dict[str, list[dict]]:
    path = Path(capture_dir) / "frames.jsonl"
    out: dict[str, list[dict]] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            out.setdefault(str(row["episode"]), []).append(row)
    for rows in out.values():
        rows.sort(key=lambda r: (float(r.get("t_s", 0.0)), str(r.get("frame_id", ""))))
    return out


def load_capture_report(capture_dir: Path) -> dict:
    path = Path(capture_dir) / "capture_report.json"
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _meta_by_name(report: dict) -> dict[str, dict]:
    return {str(e["name"]): e for e in report.get("episodes", [])}


def _plan_by_name(protocol: dict | None) -> dict[str, dict]:
    if not protocol:
        return {}
    plan = _fcw.build_fcw_plan(protocol)
    return {str(ep["episode"]): ep for ep in plan}


def _gt_ttc_s(row: dict) -> float | None:
    gap = row.get("gt_gap_m")
    if gap is None:
        return None
    ego = float(row.get("gt_speed_mps") or 0.0)
    lead = float(row.get("lead_speed_mps") or 0.0)
    rel = ego - lead
    if rel <= 1e-6:
        return None
    return float(gap) / rel


def _in_ncap_window(rows: list[dict], scenario: str, warmup_s: float) -> list[dict]:
    if _fcw._is_ped_scenario(scenario):
        t0 = float(warmup_s) + 1.0
        out = []
        for row in rows:
            t = float(row.get("t_s", 0.0))
            if t + 1e-12 < t0:
                continue
            # Contact frame is exclusive: impact impulse drops ego speed below NCAP tol.
            if row.get("ped_bbox_contact"):
                break
            out.append(row)
        return out
    out = []
    for row in rows:
        ttc = _gt_ttc_s(row)
        if ttc is None:
            continue
        if TTC_LO_S - 1e-12 <= ttc <= TTC_HI_S + 1e-12:
            out.append(row)
    return out


def _before_crash(rows: list[dict]) -> list[dict]:
    out = []
    for row in rows:
        g = row.get("gt_gap_m")
        if g is not None and float(g) <= CRASH_GAP_M + 1e-12:
            break
        if row.get("ped_bbox_contact"):
            break
        out.append(row)
    return out


def evaluate_episode(
    name: str,
    rows: list[dict],
    meta: dict,
    plan_ep: dict | None,
    protocol: dict | None,
) -> dict:
    reasons: list[str] = []
    scenario = str(meta.get("scenario") or (rows[0].get("scenario") if rows else ""))
    warmup_s = float((protocol or {}).get("warmup_s", 2.0))
    ego_width = float(
        (plan_ep or {}).get("ego_width_m")
        or (protocol or {}).get("ego_width_m", 2.1)
    )

    # 1) collision with non-target before crash criterion
    collided = bool(meta.get("collision"))
    other = meta.get("collision_other_actor")
    lead_bp = None
    if plan_ep is not None:
        lead_bp = plan_ep.get("lead_blueprint")
    if lead_bp is None and rows:
        lead_bp = rows[0].get("lead_blueprint")
    if collided:
        if other is None:
            reasons.append("collision_other_actor_missing")
        elif lead_bp is not None and str(other) != str(lead_bp):
            # Non-target hit before / instead of the intended crash criterion.
            pre = _before_crash(rows)
            last_gap = None
            for row in reversed(pre):
                if row.get("gt_gap_m") is not None:
                    last_gap = float(row["gt_gap_m"])
                    break
            if last_gap is None or last_gap > CRASH_GAP_M + 1e-12:
                reasons.append("collision_non_target_before_crash")

    # 2) speed / ego lateral in Euro NCAP window
    window = _in_ncap_window(rows, scenario, warmup_s)
    ego_kmh_target = None
    if plan_ep is not None:
        ego_kmh_target = float(plan_ep["ego_kmh"])
    elif rows:
        ego_kmh_target = float(rows[0].get("ego_kmh_target"))
    for row in window:
        if ego_kmh_target is not None:
            speed_kmh = float(row["gt_speed_mps"]) * 3.6
            if abs(speed_kmh - ego_kmh_target) > SPEED_TOL_KMH + 1e-12:
                reasons.append("speed_outside_ncap_tol")
                break
    if "speed_outside_ncap_tol" not in reasons:
        for row in window:
            lat = row.get("ego_lateral_m")
            if lat is not None and abs(float(lat)) > EGO_LATERAL_TOL_M + 1e-12:
                reasons.append("ego_lateral_outside_ncap_tol")
                break

    # 3) lead lateral offset error
    if (
        not _fcw._is_ped_scenario(scenario)
        and scenario not in ("CUTIN_CLOSE", "MOTO_CUTIN", "REVEAL")
        and plan_ep is not None
        and plan_ep.get("overlap") is not None
    ):
        expected = overlap_lateral_offset_m(float(plan_ep["overlap"]), ego_width)
        for row in window:
            meas = row.get("lead_lateral_offset_m")
            if meas is None:
                continue
            if abs(float(meas) - expected) > LEAD_LATERAL_TOL_M + 1e-12:
                reasons.append("lead_lateral_offset_error")
                break

    # 4) CCRb headway / decel
    is_ccrb = (
        scenario == "CCRb"
        or (
            plan_ep is not None
            and plan_ep.get("follow_gap_m") is not None
            and plan_ep.get("lead_decel_mps2") is not None
        )
    )
    if is_ccrb and plan_ep is not None:
        gap_onset = meta.get("gap_at_brake_onset_m")
        if gap_onset is not None:
            if abs(float(gap_onset) - float(plan_ep["follow_gap_m"])) > CCRB_HEADWAY_TOL_M + 1e-12:
                reasons.append("ccrb_headway_error")
        lead_decel = meta.get("lead_decel_mps2")
        if lead_decel is not None and plan_ep.get("lead_decel_mps2") is not None:
            if abs(float(lead_decel) - float(plan_ep["lead_decel_mps2"])) > CCRB_DECEL_TOL + 1e-12:
                reasons.append("ccrb_lead_decel_error")

    # 5/6) PED placement + sensor contact
    if _fcw._is_ped_scenario(scenario):
        start_cmd = meta.get("ped_start_lateral_m")
        if start_cmd is None and plan_ep is not None:
            start_cmd = plan_ep.get("ped_start_lateral_m")
        start_meas = meta.get("ped_start_lateral_meas_m")
        if start_cmd is not None and start_meas is not None:
            if abs(float(start_meas) - float(start_cmd)) > PED_START_LAT_TOL_M + 1e-12:
                reasons.append("ped_start_lateral_error")
        impact_meas = meta.get("ped_impact_lateral_at_cross_m")
        if plan_ep is not None and impact_meas is not None:
            near_right = bool(plan_ep.get("ped_near_side_right", True))
            expected_imp = ped_impact_lateral_m(
                float(plan_ep.get("impact_point", 0.5)), ego_width, near_right,
            )
            if abs(float(impact_meas) - expected_imp) > PED_IMPACT_LAT_TOL_M + 1e-12:
                reasons.append("ped_impact_lateral_error")
        if meta.get("first_bbox_contact_s") is not None and meta.get("first_sensor_contact_s") is None:
            reasons.append("ped_no_sensor_contact")

    # de-dupe reasons preserving order
    seen = set()
    uniq = []
    for r in reasons:
        if r not in seen:
            seen.add(r)
            uniq.append(r)

    return {
        "episode": name,
        "scenario": scenario,
        "valid": len(uniq) == 0,
        "reasons": uniq,
    }


def evaluate_capture(
    capture_dir: Path,
    protocol: dict | None = None,
) -> dict:
    frames = load_frames_by_episode(capture_dir)
    report = load_capture_report(capture_dir)
    meta_map = _meta_by_name(report)
    plan_map = _plan_by_name(protocol)

    episodes = []
    names = sorted(set(frames) | set(meta_map))
    for name in names:
        rows = frames.get(name, [])
        meta = meta_map.get(name, {"name": name, "scenario": rows[0]["scenario"] if rows else ""})
        plan_ep = plan_map.get(name)
        episodes.append(evaluate_episode(name, rows, meta, plan_ep, protocol))

    n = len(episodes)
    n_invalid = sum(1 for e in episodes if not e["valid"])
    invalid_fraction = (float(n_invalid) / float(n)) if n else 0.0
    verdict = "SET_OK" if invalid_fraction <= MAX_INVALID_FRACTION + 1e-12 else "SET_TECH_FAIL"
    return {
        "capture_dir": str(capture_dir),
        "n_episodes": n,
        "n_invalid": n_invalid,
        "invalid_fraction": invalid_fraction,
        "verdict": verdict,
        "episodes": episodes,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture", type=Path, required=True)
    p.add_argument("--protocol", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)

    protocol = None
    if args.protocol is not None:
        with args.protocol.open(encoding="utf-8") as f:
            protocol = json.load(f)

    summary = evaluate_capture(args.capture, protocol=protocol)
    text = json.dumps(summary, indent=1, ensure_ascii=False)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8") as f:
            f.write(text)
            f.write("\n")
    print(
        f"verdict={summary['verdict']} invalid_fraction={summary['invalid_fraction']:.4f} "
        f"n_invalid={summary['n_invalid']}/{summary['n_episodes']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
