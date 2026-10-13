"""P1 v2 DEV grid: hybrid vs hybrid_img x margin_frac x corridor_max_m, plus lead_hold_s on hybrid_img m0.2/c40 (offline research).

  python scripts/risk/p1_dev_grid_v2.py --frames frames.jsonl --runs-root <dev_runs>     --fusion-rows fusion.jsonl --protocol configs/risk/carla_range_coverage_protocol_p1_v2.json     --out <dir>

Runs carla_build_eval_input + carla_safe_gap_eval with source_fps=0 (run dirs as given)
and pred_k=0; writes p1_dev_grid_v2.json (f1, coverage 0-40 / 40-80, absrel).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "risk"))

NOTE = "offline research analysis; not a real-vehicle safety system"

LEAD_MODES = ("hybrid", "hybrid_img")
MARGIN_FRACS = (0.0, 0.1, 0.2)
CORRIDOR_MAX_M = (30.0, 40.0)
LEAD_HOLD_S_EXTRA = (1.0, 2.0, 3.0)  # plus hold 0 on the full base grid
HOLD_GRID_MARGIN_FRAC = 0.2
HOLD_GRID_CORRIDOR_MAX_M = 40.0
SOURCE_FPS = 0
PRED_K = 0.0


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frames", type=Path, required=True, help="capture frames.jsonl")
    ap.add_argument("--runs-root", type=Path, required=True, help="dev perception run dirs root")
    ap.add_argument("--fusion-rows", type=Path, required=True)
    ap.add_argument(
        "--protocol",
        type=Path,
        default=REPO_ROOT / "configs" / "risk" / "carla_range_coverage_protocol_p1_v2.json",
    )
    ap.add_argument("--latency", type=float, default=0.5)
    ap.add_argument("--range-offset-m", type=float, default=1.625)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / "p1_dev_grid_v2.json"
    if summary_path.exists():
        raise SystemExit(f"refusing to overwrite {summary_path}")

    build = _load("carla_build_eval_input", REPO_ROOT / "scripts" / "risk" / "carla_build_eval_input.py")
    eval_mod = _load("carla_safe_gap_eval", REPO_ROOT / "scripts" / "risk" / "carla_safe_gap_eval.py")
    metrics_mod = _load("p1_metrics", REPO_ROOT / "scripts" / "risk" / "p1_metrics.py")

    rows: list[dict] = []

    def run_cell(lead_mode: str, margin_frac: float, corridor_max_m: float, lead_hold_s: float) -> None:
        tag = f"{lead_mode}_m{margin_frac:g}_c{corridor_max_m:g}_h{lead_hold_s:g}"
        ep_path = out / f"episodes_{tag}.jsonl"
        ev_dir = out / f"eval_{tag}"
        if ep_path.exists() or (ev_dir / "eval.json").exists():
            raise SystemExit(f"refusing to overwrite outputs for {tag}")

        build_argv = [
            "--frames", str(args.frames),
            "--runs-root", str(args.runs_root),
            "--lead-mode", lead_mode,
            "--latency", str(args.latency),
            "--range-offset-m", str(args.range_offset_m),
            "--speed-source", "fused",
            "--fusion-rows", str(args.fusion_rows),
            "--lead-hold-s", str(lead_hold_s),
            "--out", str(ep_path),
        ]
        if lead_mode == "hybrid_img":
            build_argv.extend([
                "--margin-frac", str(margin_frac),
                "--corridor-max-m", str(corridor_max_m),
            ])
        rc = build.main(build_argv)
        if rc != 0:
            raise SystemExit(f"carla_build_eval_input failed for {tag}")

        rc = eval_mod.main([
            "--episodes", str(ep_path),
            "--protocol", str(args.protocol),
            "--out", str(ev_dir),
            "--pred-k", str(PRED_K),
        ])
        if rc != 0:
            raise SystemExit(f"carla_safe_gap_eval failed for {tag}")

        m = metrics_mod.metrics(str(ep_path), str(ev_dir / "eval.json"))
        bins = m.get("bins") or {}
        b040 = bins.get("0-40") or {}
        b4080 = bins.get("40-80") or {}
        rows.append({
            "lead_mode": lead_mode,
            "margin_frac": margin_frac,
            "corridor_max_m": corridor_max_m,
            "lead_hold_s": lead_hold_s,
            "source_fps": SOURCE_FPS,
            "pred_k": PRED_K,
            "f1": m.get("f1_too_close_pred_range"),
            "coverage_0_40": b040.get("coverage"),
            "coverage_40_80": b4080.get("coverage"),
            "absrel_0_40": b040.get("absrel_p50"),
            "absrel_40_80": b4080.get("absrel_p50"),
            "tag": tag,
        })

    # Existing grid at hold 0.
    for lead_mode in LEAD_MODES:
        for margin_frac in MARGIN_FRACS:
            for corridor_max_m in CORRIDOR_MAX_M:
                run_cell(lead_mode, margin_frac, corridor_max_m, 0.0)

    # Extra lead_hold_s dimension only for hybrid_img / margin 0.2 / corridor 40.
    for lead_hold_s in LEAD_HOLD_S_EXTRA:
        run_cell("hybrid_img", HOLD_GRID_MARGIN_FRAC, HOLD_GRID_CORRIDOR_MAX_M, float(lead_hold_s))

    summary = {
        "note": NOTE,
        "source_fps": SOURCE_FPS,
        "pred_k": PRED_K,
        "grid": rows,
    }
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)
        f.write(chr(10))
    print(json.dumps({"out": str(summary_path), "n": len(rows)}, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
