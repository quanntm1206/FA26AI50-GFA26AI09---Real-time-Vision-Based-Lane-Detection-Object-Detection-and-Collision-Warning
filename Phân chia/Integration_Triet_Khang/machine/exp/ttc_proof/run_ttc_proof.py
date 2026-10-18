"""CLI phases for TTC proof ablation."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from .c1_accuracy import episode_ttc_table, summarize_c1
from .counterfactual import load_a_curve, predict_outcome
from .fa import score_carla_fa
from .fixtures import build_synthetic_dataset
from .io_util import frames_by_episode, jl, write_json
from .replay import map_runs_to_episodes, replay_arm, write_warn_bundle
from .rules import first_warning, onsets, warning_series
from .stats import clopper_pearson, holm, paired_binary_mcnemar, wilcoxon_signed_rank

ROOT_DEFAULT = Path(r"D:\adas_rtx4060\ttc_proof")
PROTOCOL = Path(__file__).resolve().parents[5] / "docs" / "reports" / "Task2_Report_charts" / "ch5_assets" / "t3_ttc_proof" / "ttc_proof_protocol_v1.json"
SCORE_ASSETS = Path(__file__).resolve().parents[5] / "docs" / "reports" / "Task2_Report_charts" / "ch5_assets" / "t3_crash"


def _git_sha(cwd: Path) -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=cwd, text=True).strip()
    except Exception:
        return None


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _manifest(phase: str, out: Path, inputs: dict[str, Any]) -> None:
    repo = Path(__file__).resolve().parents[5]
    write_json(
        out / "run_manifest.json",
        {
            "phase": phase,
            "git_sha": _git_sha(repo),
            "inputs": inputs,
            "protocol": str(PROTOCOL) if PROTOCOL.exists() else None,
        },
    )


def phase_synth(args: argparse.Namespace) -> None:
    root = Path(args.data_root) / "synthetic_v1"
    man = build_synthetic_dataset(root)
    out = Path(args.out) / "synth"
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "dataset_manifest.json", man)
    _manifest("synth", out, {"data_root": str(root)})
    print(json.dumps({"ok": True, "episodes": len(man["episodes"]), "root": str(root)}, indent=2))


def _discover_real_layout(data_root: Path) -> dict[str, Any]:
    """Detect uploaded crash_v2 layout; else empty."""
    found = {}
    for name in (
        "pass1_highway_test",
        "pass1_highway_dev",
        "pass1_ped_test",
        "pass1_ped_dev",
        "fa_test_v2",
        "runtime",
    ):
        p = data_root / name
        found[name] = p if p.exists() else None
    return found


def _runtime_map(data_root: Path, splits: list[str]) -> dict[str, Path]:
    dirs: list[Path] = []
    for split in splits:
        p = Path(data_root) / "runtime" / split
        if p.is_dir():
            dirs.extend(x for x in p.iterdir() if x.is_dir())
    return map_runs_to_episodes(dirs)


def _real_crash_ready(data_root: Path) -> bool:
    layout = _discover_real_layout(Path(data_root))
    return bool(
        layout.get("pass1_highway_dev")
        and layout.get("pass1_highway_test")
        and layout.get("fa_test_v2")
        and layout.get("runtime")
        and (Path(data_root) / "pass1_highway_dev" / "frames.jsonl").is_file()
        and (Path(data_root) / "pass1_highway_dev" / "frames.jsonl").stat().st_size > 0
    )


def phase_repro_gate(args: argparse.Namespace) -> None:
    """Reproduce locked A4 summary numbers from score2 JSONs; full replay if data present."""
    out = Path(args.out) / "repro"
    out.mkdir(parents=True, exist_ok=True)
    summary = json.loads((SCORE_ASSETS / "crash_summary_v2.json").read_text(encoding="utf-8"))
    score = json.loads((SCORE_ASSETS / "score2_test_highway_b1.0.json").read_text(encoding="utf-8"))
    # Re-aggregate from per_episode
    per = score["per_episode"]
    n = len(per)
    avoided = sum(1 for x in per if x.get("avoided"))
    locked = summary["test_highway_b1.0"]["summary"]["ALL"]
    agg_ok = (n == locked["n"]) and (avoided == locked["avoided"])
    rear = [x for x in per if x.get("scenario") in ("CCRs", "CCRm", "CCRb", "MOTO", "MOTOm", "MOTOb") and x.get("ego_kmh", 99) <= 50]
    # REAR_le50 from summary
    rear_locked = summary["test_highway_b1.0"]["summary"].get("REAR_le50", {})
    rear_ok = True
    if rear_locked:
        rear_ok = (len(rear) == rear_locked["n"]) and (sum(1 for x in rear if x.get("avoided")) == rear_locked["avoided"])
    fa = summary["fa_carla_v2"]
    fa_ok = fa.get("false_onsets") == 6
    layout = _discover_real_layout(Path(args.data_root))
    replay_status = "SKIPPED_MISSING_RUNTIME"
    replay_meta: dict[str, Any] = {}
    if layout.get("pass1_highway_test") and layout.get("runtime"):
        runs = _runtime_map(Path(args.data_root), ["test_highway"])
        replay_path = out / "a4_replay_highway_test.json"
        if not runs:
            replay_status = "READY_BUT_EMPTY_RUNTIME_MAP"
        elif replay_path.exists():
            replay_status = "REPLAY_EXISTS_REFUSED_OVERWRITE"
            replay_meta = {"path": str(replay_path), "n_runs": len(runs)}
        else:
            bundle = replay_arm(
                "A4",
                layout["pass1_highway_test"],
                runs,
                threshold=3.5,
                reaction_s=1.2,
                brake=1.0,
            )
            # Compact summary for gate artifact (full outcomes kept).
            n_ep = len(bundle["episodes"])
            n_warn = sum(1 for v in bundle["episodes"].values() if v.get("t_warn_s") is not None)
            n_avoid = sum(1 for v in bundle["outcomes"].values() if v.get("avoided"))
            payload = {
                "schema": "ttc-proof-a4-replay-highway-test-v1",
                "arm": "A4",
                "threshold": 3.5,
                "n_episodes": n_ep,
                "n_with_runtime": sum(1 for v in bundle["episodes"].values() if v.get("has_run")),
                "n_warned": n_warn,
                "n_avoided_analytic": n_avoid,
                "avoid_rate_analytic": (n_avoid / n_ep) if n_ep else None,
                "episodes": bundle["episodes"],
                "outcomes": bundle["outcomes"],
            }
            write_json(replay_path, payload)
            replay_status = "A4_REPLAY_WRITTEN"
            replay_meta = {
                "path": str(replay_path),
                "n_episodes": n_ep,
                "n_with_runtime": payload["n_with_runtime"],
                "n_avoided_analytic": n_avoid,
            }
    result = {
        "score2_reaggregate_highway_ALL": {"ok": agg_ok, "n": n, "avoided": avoided, "locked": locked},
        "score2_reaggregate_REAR_le50": {"ok": rear_ok, "n": len(rear), "locked": rear_locked},
        "fa_carla_locked_onsets_6": {"ok": fa_ok, "false_onsets": fa.get("false_onsets")},
        "runtime_replay": replay_status,
        "runtime_replay_meta": replay_meta,
        "layout": {k: (str(v) if v else None) for k, v in layout.items()},
        "overall": bool(agg_ok and rear_ok and fa_ok),
    }
    write_json(out / "repro_gate.json", result)
    _manifest("repro", out, {"score_assets": str(SCORE_ASSETS)})
    print(json.dumps(result, indent=2))
    if not result["overall"]:
        raise SystemExit(2)


def phase_calib(args: argparse.Namespace) -> None:
    """Matched-FA calibration: real crash_v2 when present, else synthetic FA pool."""
    out = Path(args.out) / "calib"
    out.mkdir(parents=True, exist_ok=True)
    proto = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    data_root = Path(args.data_root)
    use_real = _real_crash_ready(data_root)

    if use_real:
        fa_gt = frames_by_episode(data_root / "fa_test_v2")
        fa_runs = _runtime_map(data_root, ["test_fa"])
        follow_eps = [ep for ep, rows in fa_gt.items() if rows[0].get("scenario") == "FOLLOW"]
        approach_gt = {}
        approach_gt.update(frames_by_episode(data_root / "pass1_highway_dev"))
        if (data_root / "pass1_ped_dev" / "frames.jsonl").is_file():
            approach_gt.update(frames_by_episode(data_root / "pass1_ped_dev"))
        approach_runs = _runtime_map(data_root, ["dev_highway", "dev_ped"])
        approach_eps = list(approach_gt.keys())
        pool_name = "fa_test_v2_FOLLOW + pass1_dev"
    else:
        syn = data_root / "synthetic_v1"
        if not syn.exists():
            build_synthetic_dataset(syn)
        fa_gt = frames_by_episode(syn / "capture")
        fa_runs = map_runs_to_episodes(list((syn / "runtime").iterdir()))
        follow_eps = [ep for ep, rows in fa_gt.items() if rows[0].get("scenario") == "FOLLOW"]
        approach_gt = fa_gt
        approach_runs = fa_runs
        approach_eps = [ep for ep, rows in fa_gt.items() if rows[0].get("scenario") != "FOLLOW"]
        pool_name = "synthetic_follow_v1"

    def fa_rate(arm: str, thr: float | None) -> float:
        from .fa import is_false_onset_carla

        false = 0
        frames = 0
        for ep in follow_eps:
            rows = fa_gt[ep]
            frames += sum(1 for r in rows if r["t_s"] >= 2.0)
            ons = onsets(arm, rows, fa_runs.get(ep), threshold=thr)
            for o in ons:
                g = next(r for r in rows if r["frame_id"] == o["frame_id"])
                if is_false_onset_carla(g):
                    false += 1
        minutes = frames * 0.1 / 60.0
        return false / minutes * 10.0 if minutes > 0 else 0.0

    def recall(arm: str, thr: float | None) -> float:
        hit = 0
        for ep in approach_eps:
            rows = approach_gt[ep]
            tw = first_warning(arm, rows, approach_runs.get(ep), threshold=thr)
            if tw is None:
                continue
            g = next((r.get("gt_gap_m") for r in rows if r["t_s"] >= tw), None)
            if g is not None and g > 2.0:
                hit += 1
        return hit / max(1, len(approach_eps))

    a4_fa = fa_rate("A4", 3.5)
    a4_rec = recall("A4", 3.5)
    curves = {"A4": [{"thr": 3.5, "fa_per_10min": a4_fa, "recall": a4_rec}]}
    chosen = {"A4": {"threshold": 3.5, "fa_per_10min": a4_fa, "recall": a4_rec}}

    for arm, grid in (
        ("A1", proto["arms"]["A1"]["grid_m"]),
        ("A2", proto["arms"]["A2"]["grid_s"]),
        ("A3_E1", proto["arms"]["A3"]["grid_s"]),
        ("A3_E3", proto["arms"]["A3"]["grid_s"]),
    ):
        pts = []
        best = None
        for thr in grid:
            fa = fa_rate(arm, thr)
            rec = recall(arm, thr)
            pts.append({"thr": thr, "fa_per_10min": fa, "recall": rec})
            if fa <= a4_fa + 1e-9:
                if best is None or rec > best["recall"]:
                    best = {"threshold": thr, "fa_per_10min": fa, "recall": rec}
        if best is None and pts:
            pts_sorted = sorted(pts, key=lambda p: (p["fa_per_10min"], -p["recall"]))
            p0 = pts_sorted[0]
            best = {"threshold": p0["thr"], "fa_per_10min": p0["fa_per_10min"], "recall": p0["recall"]}
        curves[arm] = pts
        chosen[arm] = best

    calib = {
        "schema": "ttc-proof-calibration-v1",
        "pool": pool_name,
        "real_data": use_real,
        "n_follow": len(follow_eps),
        "n_approach": len(approach_eps),
        "a4_reference_fa_per_10min": a4_fa,
        "chosen": chosen,
        "curves": curves,
        "note": (
            "Matched-FA on real fa_test_v2 FOLLOW + recall on pass1_*_dev"
            if use_real
            else "Synthetic dry-run; replace with real FA-dev when crash_v2 uploaded"
        ),
    }
    write_json(out / "calibration_v1.json", calib)
    write_json(PROTOCOL.parent / "calibration_v1.json", calib)
    _manifest("calib", out, {"data_root": str(data_root), "real": use_real})
    print(json.dumps({"real_data": use_real, "chosen": chosen}, indent=2))


def phase_test(args: argparse.Namespace) -> None:
    out = Path(args.out) / "test"
    out.mkdir(parents=True, exist_ok=True)
    calib_path = Path(args.out) / "calib" / "calibration_v1.json"
    calib = json.loads(calib_path.read_text(encoding="utf-8"))
    data_root = Path(args.data_root)
    use_real = _real_crash_ready(data_root)

    if use_real:
        gt: dict[str, list] = {}
        gt.update(frames_by_episode(data_root / "pass1_highway_test"))
        if (data_root / "pass1_ped_test" / "frames.jsonl").is_file():
            gt.update(frames_by_episode(data_root / "pass1_ped_test"))
        runs = _runtime_map(data_root, ["test_highway", "test_ped"])
        test_eps = list(gt.keys())
        pool_note = "pass1_highway_test + pass1_ped_test (once)"
    else:
        syn = data_root / "synthetic_v1"
        gt = frames_by_episode(syn / "capture")
        runs = map_runs_to_episodes(list((syn / "runtime").iterdir()))
        man = json.loads((syn / "manifest.json").read_text(encoding="utf-8"))
        test_eps = [ep for ep, m in man["episodes"].items() if m.get("split") == "test"]
        pool_note = "synthetic test split"

    thr = {
        "A0": None,
        "A1": calib["chosen"]["A1"]["threshold"],
        "A2": calib["chosen"]["A2"]["threshold"],
        "A3_E1": calib["chosen"]["A3_E1"]["threshold"],
        "A3_E3": calib["chosen"]["A3_E3"]["threshold"],
        "A4": 3.5,
        "A5": None,
    }
    curve = load_a_curve(brake=1.0)
    per_arm: dict[str, list] = {}
    for arm in thr:
        rows_out = []
        for ep in test_eps:
            g = gt[ep]
            tw = first_warning(arm, g, runs.get(ep), threshold=thr[arm])
            oc = predict_outcome(g, tw, reaction_s=1.2, brake=1.0, a_curve=curve)
            rows_out.append(
                {
                    "episode": ep,
                    "scenario": g[0].get("scenario"),
                    "has_run": runs.get(ep) is not None,
                    "t_warn_s": tw,
                    **oc,
                }
            )
        per_arm[arm] = rows_out

    def avoid_rate(arm: str) -> dict:
        xs = per_arm[arm]
        k = sum(1 for x in xs if x.get("avoided"))
        n = len(xs)
        return {"n": n, "avoided": k, "rate": k / n if n else None, "ci95": clopper_pearson(k, n)}

    summary = {arm: avoid_rate(arm) for arm in per_arm}
    a4 = [bool(x["avoided"]) for x in per_arm["A4"]]
    paired = {}
    for other in ("A0", "A1", "A2", "A3_E1", "A3_E3", "A5"):
        b = [bool(x["avoided"]) for x in per_arm[other]]
        paired[f"A4_vs_{other}"] = paired_binary_mcnemar(a4, b)
    pvals = [paired["A4_vs_A1"]["p_value"], paired["A4_vs_A2"]["p_value"]]
    paired["holm_A4_vs_A1_A2"] = holm(pvals)

    def impacts(arm):
        return [
            0.0 if x.get("avoided") else float(x.get("pred_impact_speed_mps") or 0.0)
            for x in per_arm[arm]
        ]

    diffs = [a - b for a, b in zip(impacts("A4"), impacts("A1"))]
    wil = wilcoxon_signed_rank(diffs)
    decision = {
        "C3_A4_gt_A0": summary["A4"]["rate"] is not None
        and summary["A0"]["rate"] is not None
        and summary["A4"]["rate"] > summary["A0"]["rate"]
        and paired["A4_vs_A0"]["p_value"] < 0.05,
        "C4_A4_ge_A1_A2": (summary["A4"]["rate"] or 0) >= (summary["A1"]["rate"] or 0)
        and (summary["A4"]["rate"] or 0) >= (summary["A2"]["rate"] or 0),
        "holm_A1_A2": paired["holm_A4_vs_A1_A2"],
        "note": (
            "REAL crash_v2 test-once; do not retune after seeing test"
            if use_real
            else "SYNTHETIC dry-run only; not real-data accept/reject"
        ),
    }
    result = {
        "real_data": use_real,
        "pool": pool_note,
        "n_episodes": len(test_eps),
        "n_with_runtime": sum(1 for ep in test_eps if ep in runs),
        "summary": summary,
        "paired": paired,
        "wilcoxon_A4_minus_A1_impact": wil,
        "thresholds": thr,
        "decision": decision,
    }
    write_json(out / "test_once_v1.json", result)
    for arm, bundle_eps in per_arm.items():
        write_json(out / f"per_episode_{arm}.json", bundle_eps)
    _manifest("test", out, {"calib": str(calib_path), "real": use_real})
    print(json.dumps({"real_data": use_real, "summary": summary, "decision": decision}, indent=2))


def phase_sensitivity(args: argparse.Namespace) -> None:
    out = Path(args.out) / "sensitivity"
    out.mkdir(parents=True, exist_ok=True)
    calib = json.loads((Path(args.out) / "calib" / "calibration_v1.json").read_text(encoding="utf-8"))
    data_root = Path(args.data_root)
    use_real = _real_crash_ready(data_root)
    if use_real:
        gt: dict[str, list] = {}
        gt.update(frames_by_episode(data_root / "pass1_highway_test"))
        if (data_root / "pass1_ped_test" / "frames.jsonl").is_file():
            gt.update(frames_by_episode(data_root / "pass1_ped_test"))
        runs = _runtime_map(data_root, ["test_highway", "test_ped"])
        test_eps = list(gt.keys())
        pool = "pass1_highway_test+ped_test"
    else:
        syn = data_root / "synthetic_v1"
        gt = frames_by_episode(syn / "capture")
        runs = map_runs_to_episodes(list((syn / "runtime").iterdir()))
        man = json.loads((syn / "manifest.json").read_text(encoding="utf-8"))
        test_eps = [ep for ep, m in man["episodes"].items() if m.get("split") == "test"]
        pool = "synthetic_test"
    thr = {k: calib["chosen"][k]["threshold"] for k in ("A1", "A2", "A3_E1", "A3_E3")}
    thr["A4"] = 3.5
    grid = []
    for tau in (0.8, 1.2, 1.6):
        for b in (0.4, 1.0):
            curve = load_a_curve(brake=b)
            cell = {"reaction_s": tau, "brake": b, "arms": {}}
            for arm in ("A0", "A1", "A2", "A4"):
                k = 0
                for ep in test_eps:
                    tw = first_warning(arm, gt[ep], runs.get(ep), threshold=thr.get(arm))
                    oc = predict_outcome(gt[ep], tw, reaction_s=tau, brake=b, a_curve=curve)
                    k += int(bool(oc.get("avoided")))
                cell["arms"][arm] = {"avoided": k, "n": len(test_eps), "rate": k / len(test_eps)}
            cell["A4_minus_A1"] = cell["arms"]["A4"]["rate"] - cell["arms"]["A1"]["rate"]
            cell["A4_minus_A2"] = cell["arms"]["A4"]["rate"] - cell["arms"]["A2"]["rate"]
            grid.append(cell)
    sign_ok = all(c["A4_minus_A1"] >= 0 and c["A4_minus_A2"] >= 0 for c in grid)
    doc = {
        "grid": grid,
        "pool": pool,
        "real_data": use_real,
        "A4_advantage_sign_holds": sign_ok,
    }
    write_json(out / "sensitivity_v1.json", doc)
    _manifest("sensitivity", out, {"real": use_real})
    print(json.dumps({"real_data": use_real, "sign_holds": sign_ok, "n_cells": len(grid)}, indent=2))


def phase_c1(args: argparse.Namespace) -> None:
    out = Path(args.out) / "c1"
    out.mkdir(parents=True, exist_ok=True)
    data_root = Path(args.data_root)
    use_real = _real_crash_ready(data_root)
    if use_real:
        # Prefer optional capture_fcw_v2 (C1 claim pack) when present; else pass1 test.
        opt = data_root / "optional" / "capture_fcw_v2"
        opt_rt = data_root / "optional" / "runtime_fcw_v2_51"
        if (opt / "frames.jsonl").is_file() and opt_rt.is_dir():
            gt = frames_by_episode(opt)
            runs = map_runs_to_episodes([p for p in opt_rt.iterdir() if p.is_dir()])
            pool = "optional/capture_fcw_v2"
        else:
            gt = {}
            gt.update(frames_by_episode(data_root / "pass1_highway_test"))
            if (data_root / "pass1_ped_test" / "frames.jsonl").is_file():
                gt.update(frames_by_episode(data_root / "pass1_ped_test"))
            runs = _runtime_map(data_root, ["test_highway", "test_ped"])
            pool = "pass1_*_test"
    else:
        syn = data_root / "synthetic_v1"
        if not syn.exists():
            build_synthetic_dataset(syn)
        gt = frames_by_episode(syn / "capture")
        runs = map_runs_to_episodes(list((syn / "runtime").iterdir()))
        pool = "synthetic_v1"
    tables = []
    for ep, rows in gt.items():
        if rows[0].get("scenario") == "FOLLOW":
            continue
        if ep not in runs:
            continue
        tables.append(episode_ttc_table(rows, runs[ep]))
    summary = summarize_c1(tables)
    summary["pool"] = pool
    summary["real_data"] = use_real
    summary["n_tables"] = len(tables)
    write_json(out / "c1_accuracy_v1.json", summary)
    _manifest("c1", out, {"pool": pool, "real": use_real})
    print(json.dumps(summary, indent=2))



def phase_ccd_eval(args: argparse.Namespace) -> None:
    from .ccd_eval import run_pilot
    out = Path(args.out) / "ccd"
    cands = [
        Path(r"D:/adas_rtx4060/yolov10s_det/best.pt"),
        Path(r"D:/adas_rtx4060/yolov10s_det/yolov10s_best.pt"),
    ]
    # handoff path used earlier in project
    hand = Path(r"G:/My Drive/ADAS")
    if hand.exists():
        cands.extend(list(hand.glob("**/yolov10s_best.pt"))[:5])
    w = next((c for c in cands if c.is_file()), None)
    res = run_pilot(Path(args.ccd_root), out, weights=w)
    print(__import__("json").dumps(res, indent=2))



def phase_ccd_prep(args: argparse.Namespace) -> None:
    """Copy CCD annotations + sample videos locally."""
    import random
    import shutil
    from .ccd_eval import parse_crash_ann

    src = Path(r"G:\\My Drive\\ADAS\\data\\canonical\\CCD")
    dst = Path(args.ccd_root)
    dst.mkdir(parents=True, exist_ok=True)
    for sub in ("annotations", "manifests"):
        s, d = src / sub, dst / sub
        if s.exists():
            if d.exists():
                shutil.rmtree(d)
            shutil.copytree(s, d)
    rng = random.Random(17)
    anns = parse_crash_ann(src / "annotations" / "Crash-1500.txt")
    ego = [a["video_id"] for a in anns if a.get("ego_involved")]
    rng.shuffle(ego)
    ego = ego[: args.n_crash]
    normals = [p.name for p in sorted((src / "videos" / "normal").glob("*.mp4"))]
    rng.shuffle(normals)
    normals = normals[: args.n_normal]
    vdst = dst / "videos"
    (vdst / "crash").mkdir(parents=True, exist_ok=True)
    (vdst / "normal").mkdir(parents=True, exist_ok=True)
    copied = {"crash": [], "normal": []}
    for vid in ego:
        name = f"{int(vid):06d}.mp4"
        src_p = src / "videos" / "crash" / name
        if src_p.exists():
            shutil.copy2(src_p, vdst / "crash" / name)
            copied["crash"].append(name)
    for name in normals:
        shutil.copy2(src / "videos" / "normal" / name, vdst / "normal" / name)
        copied["normal"].append(name)
    write_json(
        dst / "ccd_pilot_manifest.json",
        {
            "seed": 17,
            "copied": copied,
            "n_crash_requested": args.n_crash,
            "n_ego_pool": sum(1 for a in anns if a.get("ego_involved")),
        },
    )
    print(__import__("json").dumps({"copied_crash": len(copied["crash"]), "copied_normal": len(copied["normal"]), "dst": str(dst)}, indent=2))


def phase_inputs_manifest(args: argparse.Namespace) -> None:
    root = Path(args.data_root)
    files = []
    for p in root.rglob("*"):
        if p.is_file() and p.stat().st_size < 200_000_000:
            if p.suffix.lower() in {".json", ".jsonl", ".md", ".txt", ".gz"} or p.name.endswith(".jsonl.gz"):
                files.append({"path": str(p.relative_to(root)).replace("\\", "/"), "sha256": _sha256_file(p), "bytes": p.stat().st_size})
    write_json(root / "inputs_manifest.json", {"n": len(files), "files": files})
    print(json.dumps({"n": len(files), "out": str(root / "inputs_manifest.json")}, indent=2))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="TTC proof ablation runner")
    ap.add_argument("--data-root", default=str(ROOT_DEFAULT / "data"))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[3] / "artifacts" / "ttc_proof_v1"))
    ap.add_argument("--ccd-root", default=str(ROOT_DEFAULT / "ccd"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("synth")
    sub.add_parser("repro-gate")
    sub.add_parser("calib")
    sub.add_parser("test")
    sub.add_parser("sensitivity")
    sub.add_parser("c1")
    sub.add_parser("ccd-eval")
    p_ccd = sub.add_parser("ccd-prep")
    p_ccd.add_argument("--n-crash", type=int, default=20)
    p_ccd.add_argument("--n-normal", type=int, default=20)
    sub.add_parser("inputs-manifest")
    p_all = sub.add_parser("all-offline")
    args = ap.parse_args(argv)
    if args.cmd == "synth":
        phase_synth(args)
    elif args.cmd == "repro-gate":
        phase_repro_gate(args)
    elif args.cmd == "calib":
        phase_calib(args)
    elif args.cmd == "test":
        phase_test(args)
    elif args.cmd == "sensitivity":
        phase_sensitivity(args)
    elif args.cmd == "c1":
        phase_c1(args)
    elif args.cmd == "ccd-eval":
        phase_ccd_eval(args)
    elif args.cmd == "ccd-prep":
        phase_ccd_prep(args)
    elif args.cmd == "inputs-manifest":
        phase_inputs_manifest(args)
    elif args.cmd == "all-offline":
        phase_synth(args)
        phase_repro_gate(args)
        phase_calib(args)
        phase_test(args)
        phase_sensitivity(args)
        phase_c1(args)
        phase_inputs_manifest(args)
    else:
        raise SystemExit(f"unknown {args.cmd}")


if __name__ == "__main__":
    main()
