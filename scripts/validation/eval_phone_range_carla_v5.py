#!/usr/bin/env python3
"""Lead range on CARLA capture v5: PC fused vs PC size cue vs phone size-prior replica (report, validation_protocol_v1 depth.carla).

Same frames and the same selected lead for every method (P1 v2 locked selection: hybrid_img, margin 0.2, corridor 40 m,
LeadHold 2 s; episodes from carla_build_eval_input.py with the additive lead_track_id field). The phone replica applies the
app RangeSizePrior to the lead's detector box (track_frames bbox, CARLA exact fy). Ranges are bumper gaps: the PC values are
camera range - 1.625 m (P1 offset); phone_app uses the app default bumper offset 1.6 m, phone_same_offset uses 1.625 m.
Offline research analysis in simulation; not a real-vehicle safety system.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
PROTO_ROOT = HERE.parents[2]
NOTE = "offline research analysis in simulation; not a real-vehicle safety system"
BINS = {"0-20": (0, 20), "20-40": (20, 40), "0-40": (0, 40), "40-80": (40, 80)}
PC_OFFSET_M = 1.625


def _load_rsp():
    path = PROTO_ROOT / "src/adas_baselines/app/range_size_prior.py"
    spec = importlib.util.spec_from_file_location("range_size_prior", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["range_size_prior"] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def _open(path: Path):
    return gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else open(path, encoding="utf-8")


def load_boxes(runs_root: Path) -> dict[tuple[str, str], tuple[list[float], str]]:
    boxes: dict[tuple[str, str], tuple[list[float], str]] = {}
    for f in sorted(runs_root.glob("*/track_frames.jsonl*")):
        with _open(f) as fh:
            for line in fh:
                row = json.loads(line)
                for det in row.get("detections") or []:
                    boxes[(row["frame_id"], str(det["track_id"]))] = (det["bbox_xyxy_px"], det.get("broad_class") or det.get("label"))
    return boxes


def bin_metrics(pred: list[float | None], gt: list[float]) -> dict:
    out = {}
    g_all = np.asarray(gt, float)
    p_all = np.asarray([np.nan if p is None else p for p in pred], float)
    for name, (lo, hi) in BINS.items():
        m = (g_all >= lo) & (g_all < hi)
        n = int(m.sum())
        if n == 0:
            out[name] = {"n": 0}
            continue
        p, g = p_all[m], g_all[m]
        ok = np.isfinite(p) & (p > 0)
        ar = np.abs(p[ok] - g[ok]) / g[ok]
        out[name] = {
            "n": n,
            "coverage": float(ok.mean()),
            "absrel_p50": float(np.median(ar)) if ok.any() else None,
            "absrel_p95": float(np.percentile(ar, 95)) if ok.any() else None,
            "signed_median_rel": float(np.median((p[ok] - g[ok]) / g[ok])) if ok.any() else None,
        }
    return out


def run(args) -> dict:
    rsp = _load_rsp()
    prior = rsp.RangeSizePrior.from_path(args.phone_prior)
    cam = json.loads(Path(args.camera).read_text(encoding="utf-8"))
    fy = float(cam["fy"])
    boxes = load_boxes(Path(args.runs_root))
    rows = [json.loads(l) for l in open(args.episodes, encoding="utf-8") if l.strip()]
    gt, methods = [], defaultdict(list)
    adverse = []
    missing_box = 0
    for r in rows:
        if r.get("gt_gap_m") is None:
            continue
        gt.append(float(r["gt_gap_m"]))
        adverse.append(bool(r.get("weather_adverse")))
        methods["pc_fused"].append(r.get("pred_range_m"))
        sc = r.get("lead_size_cue_m")
        methods["pc_size_cue"].append(None if sc is None else float(sc) - PC_OFFSET_M)
        tid = r.get("lead_track_id")
        app = same = None
        if tid is not None:
            hit = boxes.get((r["frame_id"], str(tid)))
            if hit is None:
                missing_box += 1
            else:
                (x1, y1, x2, y2), cls = hit
                e_app = prior.estimate(cls, y2 - y1, fy)
                e_same = prior.estimate(cls, y2 - y1, fy, bumper_offset_m=PC_OFFSET_M)
                app = e_app.range_m if e_app else None
                same = e_same.range_m if e_same else None
        methods["phone_app"].append(app)
        methods["phone_same_offset"].append(same)
    result = {}
    for m, pred in methods.items():
        result[m] = {"all": bin_metrics(pred, gt)}
        for flag, name in ((False, "clear"), (True, "adverse")):
            idx = [i for i, a in enumerate(adverse) if a == flag]
            result[m][name] = bin_metrics([pred[i] for i in idx], [gt[i] for i in idx])
    payload = {
        "schema": "validation-phone-range-carla-v5-v1",
        "episodes": str(args.episodes),
        "episodes_sha256": hashlib.sha256(Path(args.episodes).read_bytes()).hexdigest(),
        "fy": fy, "n_frames": len(gt), "lead_box_missing": missing_box,
        "selection": "P1 v2 locked (hybrid_img, margin 0.2, corridor 40 m, LeadHold 2 s)",
        "methods": result, "git_commit": args.git_commit, "note": NOTE,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "phone_range_carla_v5.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    lines = ["# Lead range on CARLA v5 — PC vs phone replica (report)", "", f"frames {len(gt)}, lead box missing {missing_box}, fy {fy:g}", "",
             "| method | split | bin | n | coverage | AbsRel p50 | p95 | signed median |", "|---|---|---|---:|---:|---:|---:|---:|"]
    for m, d in result.items():
        for split in ("all", "clear", "adverse"):
            for b, v in d[split].items():
                if v.get("n"):
                    f = lambda x: "-" if x is None else f"{x:.3f}"  # noqa: E731
                    lines.append(f"| {m} | {split} | {b} | {v['n']} | {v['coverage']:.3f} | {f(v['absrel_p50'])} | {f(v['absrel_p95'])} | {f(v['signed_median_rel'])} |")
    lines += ["", f"_{NOTE}_"]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--camera", required=True)
    ap.add_argument("--phone-prior", required=True)
    ap.add_argument("--git-commit", default=None)
    ap.add_argument("--out", required=True)
    p = run(ap.parse_args(argv))
    print(json.dumps({"n_frames": p["n_frames"], "lead_box_missing": p["lead_box_missing"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
