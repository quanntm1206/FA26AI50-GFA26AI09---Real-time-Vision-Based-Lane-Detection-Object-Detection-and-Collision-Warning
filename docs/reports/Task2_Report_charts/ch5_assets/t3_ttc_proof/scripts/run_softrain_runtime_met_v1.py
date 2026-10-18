# -*- coding: utf-8 -*-
"""N2: SoftRain/Fog FCW runtime export + met sensitivity mirror WetCloudy."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(r"D:\wt_ttc_proof")
# Resolve Integration_Triet_Khang even with non-ASCII folder name
INT = next(
    p
    for p in ROOT.iterdir()
    if p.is_dir() and (p / "Integration_Triet_Khang" / "runtime" / "parallel_perception.py").exists()
) / "Integration_Triet_Khang"
KHANG_PARENT = next(
    p
    for p in Path(r"D:\adas_rtx4060\int01w\repo").iterdir()
    if p.is_dir() and (p / "Integration_Triet_Khang" / "khang" / "fusion_hook.py").exists()
) / "Integration_Triet_Khang"

DATA = Path(r"D:\adas_rtx4060\ttc_proof\data\crash_v2_20261016")
CAP = DATA / "optional" / "capture_fcw_softrain_fog"
RT = DATA / "optional" / "runtime_fcw_softrain_fog"
RIE = ROOT / "docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2"
PY = Path(r"D:\adas_rtx4060\win_gpu_venv\Scripts\python.exe")
DET = Path(r"D:\adas_rtx4060\ttc_proof\data\yolov8s\result_yolov8s_seed17.json")
MASK = Path(r"D:\adas_rtx4060\results_all\result_yolov8s-seg_seed17.json")
ONNX = Path(r"D:\adas_rtx4060\int01\models\lane_onnx")
LANE_ROLES = KHANG_PARENT / "quan_provides" / "lane_roles.json"
if not LANE_ROLES.exists():
    LANE_ROLES = next(Path(r"D:\adas_rtx4060\int01w\repo").rglob("lane_roles.json"))
CAMERA = CAP / "camera.json"
CALIB = Path(r"D:\adas_rtx4060\ttc_proof\afk_10h\artifacts\ttc_proof_real\calib\calibration_v1.json")

# Ensure seg best next to result json
seg_best = MASK.parent / "yolov8s-seg_best.pt"
if not seg_best.exists():
    src = MASK.parent / "runs" / "yolov8s-seg_seed17" / "weights" / "best.pt"
    if src.exists():
        shutil.copy2(src, seg_best)


def _geo_root() -> Path:
    return next(
        p
        for p in Path(r"D:\adas_rtx4060\int01w\repo").rglob("adas-geodepth")
        if p.is_dir() and (p / "src" / "geodepth").is_dir()
    )


def _pp_env(*, camera: Path, hook_out: Path) -> dict:
    env = os.environ.copy()
    geo = _geo_root()
    env["PYTHONPATH"] = os.pathsep.join(
        [
            str(INT / "runtime"),
            str(INT / "machine"),
            str(KHANG_PARENT),
            str(geo / "src"),
            str(ROOT / "object_rv2" / "parallel_pipeline"),
            str(ROOT / "object_rv2"),
        ]
    )
    env["PYTHONIOENCODING"] = "utf-8"
    env["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    hook_cfg = geo / "configs" / "integration" / "hook.yaml"
    if hook_cfg.exists():
        env["GEODEPTH_HOOK_CONFIG"] = str(hook_cfg)
    size_prior = geo / "results" / "submission_meta" / "size_prior_v1.json"
    residual = geo / "results" / "model" / "b_shape_ens_48_b_residual.json"
    hook_out.mkdir(parents=True, exist_ok=True)
    env["GEODEPTH_SIZE_PRIOR"] = str(size_prior)
    env["GEODEPTH_CAMERA"] = str(camera)
    env["GEODEPTH_RESIDUAL"] = str(residual) if residual.exists() else ""
    env["GEODEPTH_HOOK_OUT"] = str(hook_out)
    env["GEODEPTH_DEPTH_SHA"] = "0" * 64
    return env


def export_runtime() -> dict:
    RT.mkdir(parents=True, exist_ok=True)
    frames_root = CAP / "frames"
    eps = sorted([p.name for p in frames_root.iterdir() if p.is_dir()])
    results = []
    for ep in eps:
        out = RT / ep
        partial = Path(str(out) + ".partial")
        risk = out / "parallel" / "track_range_risk.jsonl"
        if risk.exists() and risk.stat().st_size > 0:
            results.append({"episode": ep, "status": "skip_exists", "out": str(out)})
            print("skip", ep, flush=True)
            continue
        if out.exists():
            shutil.rmtree(out)
        if partial.exists():
            shutil.rmtree(partial)
        cmd = [
            str(PY),
            str(INT / "runtime" / "parallel_perception.py"),
            "--images",
            str(frames_root / ep),
            "--out-dir",
            str(out),
            "--det-result",
            str(DET),
            "--mask-result",
            str(MASK),
            "--lane-roles",
            str(LANE_ROLES),
            "--onnx-dir",
            str(ONNX),
            "--camera",
            str(CAMERA),
            "--fusion-hook",
            "khang.fusion_hook:hook",
            "--fcw-scale",
            "--fcw-lead-source",
            "lane+corridor-strict",
            "--every",
            "depth=3",
            "--source-fps",
            "10",
            "--warmup",
            "2",
            "--corridor",
            "on",
        ]
        print("RUN", ep, flush=True)
        hook_out = RT / "_hooks" / ep
        proc = subprocess.run(cmd, env=_pp_env(camera=CAMERA, hook_out=hook_out), cwd=str(ROOT))
        ok = proc.returncode == 0 and risk.exists()
        results.append(
            {
                "episode": ep,
                "status": "ok" if ok else "fail",
                "returncode": proc.returncode,
                "out": str(out),
                "has_risk": risk.exists(),
            }
        )
        if not ok:
            print("FAIL", ep, "rc", proc.returncode, flush=True)
    return {"n": len(eps), "episodes": results, "n_ok": sum(1 for r in results if r["status"] in ("ok", "skip_exists"))}


def _load_ttc():
    pkg = [p for p in ROOT.rglob("ttc_proof/__init__.py") if "machine" in str(p) and "exp" in str(p)][0].parent
    sys.path.insert(0, str(pkg.parent))
    from ttc_proof.counterfactual import load_a_curve, predict_outcome
    from ttc_proof.io_util import frames_by_episode
    from ttc_proof.replay import map_runs_to_episodes
    from ttc_proof.rules import first_warning

    return frames_by_episode, map_runs_to_episodes, first_warning, load_a_curve, predict_outcome


def met_eval(runtime_summary: dict) -> dict:
    frames_by_episode, map_runs_to_episodes, first_warning, load_a_curve, predict_outcome = _load_ttc()
    gt = frames_by_episode(CAP)
    runs = map_runs_to_episodes([p for p in RT.iterdir() if p.is_dir()])
    calib = json.loads(CALIB.read_text(encoding="utf-8-sig")) if CALIB.exists() else {"chosen": {}}
    thr = {
        "A0": None,
        "A1": (calib.get("chosen") or {}).get("A1", {}).get("threshold", 10),
        "A2": (calib.get("chosen") or {}).get("A2", {}).get("threshold", 1.0),
        "A4": 3.5,
    }
    # weather per episode from first gt row
    ep_weather = {ep: (rows[0].get("weather") if rows else None) for ep, rows in gt.items()}
    adverse_counts = Counter()
    for rows in gt.values():
        if not rows:
            continue
        w = rows[0].get("weather")
        adv = bool(rows[0].get("weather_adverse"))
        adverse_counts[f"{w}|adverse={adv}"] += 1

    locked_tau, locked_brake = 1.2, 1.0
    cells_locked = {}
    by_weather_eps = defaultdict(list)
    for ep, rows in gt.items():
        if ep not in runs:
            continue
        by_weather_eps[ep_weather[ep]].append(ep)

    def eval_cell(weather: str, tau: float, brake: float):
        eps = by_weather_eps.get(weather) or []
        curve = load_a_curve(brake=brake)
        arms = {}
        for arm in ("A0", "A1", "A2", "A4"):
            k = 0
            for ep in eps:
                tw = first_warning(arm, gt[ep], runs[ep], threshold=thr.get(arm), debounce=2)
                oc = predict_outcome(gt[ep], tw, reaction_s=tau, brake=brake, a_curve=curve)
                k += int(bool(oc.get("avoided")))
            n = len(eps)
            arms[arm] = {"n": n, "avoided": k, "rate": (k / n if n else 0.0)}
        holds = arms["A4"]["rate"] >= arms["A1"]["rate"] and arms["A4"]["rate"] >= arms["A2"]["rate"]
        return {
            **{a: arms[a] for a in arms},
            "sign_hold": {
                "A4_minus_A1": arms["A4"]["rate"] - arms["A1"]["rate"],
                "A4_minus_A2": arms["A4"]["rate"] - arms["A2"]["rate"],
                "holds": holds,
            },
            "n_with_runtime": len(eps),
        }

    weathers = sorted(by_weather_eps.keys())
    for w in weathers:
        cells_locked[w] = eval_cell(w, locked_tau, locked_brake)

    grid = []
    for w in weathers:
        for tau in (0.8, 1.2, 1.6):
            for b in (0.4, 1.0):
                cell = eval_cell(w, tau, b)
                grid.append(
                    {
                        "weather": w,
                        "reaction_s": tau,
                        "brake": b,
                        "arms": {a: {"avoided": cell[a]["avoided"], "n": cell[a]["n"], "rate": cell[a]["rate"]} for a in ("A0", "A1", "A2", "A4")},
                        "A4_minus_A1": cell["sign_hold"]["A4_minus_A1"],
                        "A4_minus_A2": cell["sign_hold"]["A4_minus_A2"],
                        "holds": cell["sign_hold"]["holds"],
                    }
                )

    overall = all(cells_locked[w]["sign_hold"]["holds"] for w in weathers) if weathers else False
    grid_all = all(g["holds"] for g in grid) if grid else False
    per_ep = []
    curve = load_a_curve(brake=locked_brake)
    for ep, rows in sorted(gt.items()):
        run = runs.get(ep)
        rec = {"episode": ep, "weather": ep_weather[ep], "has_runtime": run is not None}
        if run:
            for arm in ("A0", "A1", "A2", "A4"):
                tw = first_warning(arm, rows, run, threshold=thr.get(arm), debounce=2)
                oc = predict_outcome(rows, tw, reaction_s=locked_tau, brake=locked_brake, a_curve=curve)
                rec[arm] = bool(oc.get("avoided"))
                rec[f"{arm}_t_warn_s"] = tw
        per_ep.append(rec)

    out = {
        "schema": "sensitivity-met-softrain-fog-v1",
        "utc": datetime.now(timezone.utc).isoformat(),
        "question": "Does A4>=A1/A2 sign hold on SoftRain/HardRain/Foggy FCW pack (mirror WetCloudy)?",
        "status": "EVALUATED",
        "claim_status": "Established" if overall else "Established-negative",
        "pool": "optional/capture_fcw_softrain_fog + optional/runtime_fcw_softrain_fog",
        "calib_path": str(CALIB),
        "thresholds": thr,
        "deploy_lock": {"reaction_s": locked_tau, "brake": locked_brake},
        "runtime_export": runtime_summary,
        "weather_adverse_frame_counts": dict(adverse_counts),
        "cells_reaction1.2_brake1.0": cells_locked,
        "overall_sign_holds_locked_cell": overall,
        "grid_tau_brake": grid,
        "grid_sign_holds_all_cells": grid_all,
        "sign_holds": overall,
        "mirror_of": "results/rie_v2/sensitivity_met_wetcloudy_v1.json",
        "limitations": [
            "optional 8-ep SoftRain/Fog pack (not matched-FA locked)",
            "runtime produced on this machine via parallel_perception + khang.fusion_hook",
            "no ClearNoon paired cell in this pack (unlike WetCloudy)",
        ],
        "n_frame_rows": sum(len(v) for v in gt.values()),
        "weather_counts": dict(Counter(ep_weather[ep] for ep in gt)),
    }
    path = RIE / "sensitivity_met_softrain_v1.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (RIE / "sensitivity_met_softrain_v1_per_episode.json").write_text(
        json.dumps({"utc": out["utc"], "per_episode": per_ep}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "sign_holds": overall,
                "grid_all": grid_all,
                "claim_status": out["claim_status"],
                "cells": {w: cells_locked[w]["sign_hold"] for w in cells_locked},
                "runtime_ok": runtime_summary.get("n_ok"),
            },
            indent=2,
        )
    )
    print("wrote", path)
    return out


def main():
    runtime_summary = export_runtime()
    (RIE / "runtime_fcw_softrain_fog_export_v1.json").write_text(
        json.dumps({"utc": datetime.now(timezone.utc).isoformat(), **runtime_summary}, indent=2) + "\n",
        encoding="utf-8",
    )
    if runtime_summary["n_ok"] < runtime_summary["n"]:
        print("RUNTIME INCOMPLETE", runtime_summary, flush=True)
        # still try met on whatever exists
    met_eval(runtime_summary)


if __name__ == "__main__":
    main()