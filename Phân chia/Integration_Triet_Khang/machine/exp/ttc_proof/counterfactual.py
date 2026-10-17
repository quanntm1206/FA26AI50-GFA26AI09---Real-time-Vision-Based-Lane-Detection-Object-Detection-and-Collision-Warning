"""Analytic counterfactual outcomes from pass-1 kinematics + brake curve."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

_T3 = Path(__file__).resolve().parents[5] / "docs" / "reports" / "Task2_Report_charts" / "ch5_assets" / "t3_crash"
# worktree path: D:\wt_ttc_proof\Phân chia\...\machine\exp\ttc_proof -> parents[5] is wt root? 
# PKG = wt / Phân chia / Integration... / machine / exp / ttc_proof
# parents[0]=ttc_proof,1=exp,2=machine,3=Integration,4=Phân chia,5=wt
if str(_T3) not in sys.path:
    sys.path.insert(0, str(_T3))
import crash_predict as cp  # noqa: E402

DEFAULT_CALIB = Path(__file__).resolve().parents[5] / "docs" / "reports" / "Task2_Report_charts" / "ch5_assets" / "t3_crash" / "brake_calib_v1.json"


def load_a_curve(calib_path: str | Path | None = None, brake: float = 1.0) -> list[float]:
    p = Path(calib_path) if calib_path else DEFAULT_CALIB
    data = json.loads(p.read_text(encoding="utf-8"))
    key = f"{float(brake):g}"
    if key not in data.get("a_curve_mps2", {}):
        # try "1.0" / "0.4"
        key = f"{float(brake):.1f}"
    return list(data["a_curve_mps2"][key])


def predict_outcome(
    rows: list[dict[str, Any]],
    t_warn_s: float | None,
    *,
    reaction_s: float = 1.2,
    brake: float = 1.0,
    a_curve: list[float] | None = None,
    crash_gap_m: float = 0.5,
) -> dict[str, Any]:
    """Map warning time -> analytic avoided / impact.

    A0 / no warning => use pass-1 crash kinematics (gap<=0.5).
    """
    if not rows:
        return {"predictable": False, "avoided": False, "outcome": "no_data"}
    if t_warn_s is None:
        # no system / no warn: collision if min gap <= threshold
        gaps = [r["gt_gap_m"] for r in rows if r.get("gt_gap_m") is not None]
        min_gap = min(gaps) if gaps else None
        hit = next((r for r in rows if r.get("gt_gap_m") is not None and r["gt_gap_m"] <= crash_gap_m), None)
        if hit is None and (min_gap is None or min_gap > crash_gap_m):
            return {
                "predictable": True,
                "avoided": True,
                "outcome": "no_crash_pass1",
                "pred_collision": False,
                "pred_min_gap_m": min_gap,
                "pred_impact_speed_mps": None,
                "t_brake_s": None,
            }
        v0 = 0.0
        if hit is not None:
            v0 = max(0.0, float(hit["gt_speed_mps"]) - float(hit.get("lead_speed_mps") or 0.0))
        return {
            "predictable": True,
            "avoided": False,
            "outcome": "no_warning",
            "pred_collision": True,
            "pred_min_gap_m": min_gap,
            "pred_impact_speed_mps": v0,
            "t_brake_s": None,
        }

    t_brake = float(t_warn_s) + float(reaction_s)
    curve = a_curve if a_curve is not None else load_a_curve(brake=brake)
    pred = cp.predict(rows, t_brake, curve)
    if not pred.get("predictable"):
        return {**pred, "avoided": False, "outcome": "unpredictable", "t_brake_s": t_brake}
    avoided = (not pred.get("pred_collision")) and (
        pred.get("pred_min_gap_m") is None or pred["pred_min_gap_m"] > crash_gap_m
    )
    return {
        **pred,
        "avoided": bool(avoided),
        "outcome": "avoided" if avoided else "collision",
        "t_brake_s": t_brake,
    }
