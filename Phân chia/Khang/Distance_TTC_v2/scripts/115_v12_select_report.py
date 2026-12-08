"""v12 part B: merge the KITTI-only selection runs into outputs/<utc>_v12_select/{results.json,results.md} and write the DRAFT protocol.

  PY=/d/adas_work/.venv/Scripts/python.exe
  $PY scripts/115_v12_select_report.py --depth-run <dir> --track-run <dir> --l2-cv-run <dir> --l2-final-run <dir>
Reads the result JSONs only (no recomputation); every number in results.md is formatted from them. Writes protocols/protocol_v12_draft.json
(a DRAFT: rung configs, weight / cache hashes, latency; no lock file is created and no val / eval set is read)."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.config import PROJECT_DIR, load_config, out_dir

CACHE = PROJECT_DIR / "outputs" / "_cache_v12"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rel(p):
    p = Path(p).resolve()
    try:
        return str(p.relative_to(PROJECT_DIR)).replace("\\", "/")
    except ValueError:
        return str(p)


def ci(v, nd=4):
    return f"{v['est']:+.{nd}f} [{v['lo']:+.{nd}f}, {v['hi']:+.{nd}f}]"


def tbl(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    for k in ("depth-run", "track-run", "l2-cv-run", "l2-final-run"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args()
    cfg = load_config()
    dr, tr, lc, lf = (
        Path(x) for x in (a.depth_run, a.track_run, a.l2_cv_run, a.l2_final_run)
    )
    D = json.loads((dr / "results.json").read_text())
    T = json.loads((tr / "results.json").read_text())
    C = json.loads((lc / "cv.json").read_text())
    Fin = json.loads((lf / "final.json").read_text())
    kl = {
        p.name: sha(p)
        for p in sorted(CACHE.glob("*.csv")) + sorted(CACHE.glob("*.jsonl"))
    }
    det_meta = json.loads((CACHE / "object_det_meta.json").read_text())
    lane_meta = json.loads((CACHE / "object_lane_meta.json").read_text())
    run = out_dir(cfg, "v12_select")
    md = ["# v12 part B: KITTI-only selection of the new ladder rungs", ""]
    md += [
        f"Runs: depth `{rel(dr)}`, tracking `{rel(tr)}`, L2 CV `{rel(lc)}`, L2 final `{rel(lf)}`. No KITTI Object val label, no B1-eval row and no nuScenes val data were read.",
        f"Population: KITTI Object 3DOP TRAIN, head population (df_exact>0, 6 classes, no truncation filter) with z_near>0.5: n={D['n_pop']}, {D['n_clusters']} dHash clusters, 5-fold cluster CV (seed 17), bootstrap over clusters (seed 17, 2000).",
        f"Detector = D1 (ONNX sha256 `{det_meta['model_sha256'][:16]}`), class map {json.dumps(det_meta['class_map'])}; lanes = CLRNet-R18 (sha256 `{lane_meta['model_sha256'][:16]}`).",
        "",
        "## A. Depth ladder, out-of-fold, KITTI Object train (AbsRel, 95% cluster CI)",
        "",
    ]
    rows = []
    for r in ("D0", "D1", "D2", "D3", "D4"):
        c = []
        for box in ("gt", "yolo"):
            for gt in ("z_near", "df_exact"):
                e = D["rungs"][f"{r}|{box}|{gt}"]
                c.append(
                    f"{e['metrics']['abs_rel']:.4f} [{e['ci']['abs_rel']['lo']:.4f}, {e['ci']['abs_rel']['hi']:.4f}]"
                )
        e = D["rungs"][f"{r}|gt|z_near"]["metrics"]
        rows.append([r] + c + [f"{e['rmse']:.3f}", f"{e['d1']:.3f}"])
    md.append(
        tbl(
            [
                "rung",
                "GT box, z_near",
                "GT box, df_exact",
                "D1 box, z_near",
                "D1 box, df_exact",
                "RMSE (GT box, z_near)",
                "delta1",
            ],
            rows,
        )
    )
    md += [
        "",
        "Paired AbsRel delta vs the previous rung (negative = better); D4-D2 added because D3 is not kept:",
        "",
    ]
    rows = []
    for k, v in D["paired_deltas_vs_previous_rung"].items():
        cur, rest = k.split("-", 1)
        prev, box, gt = (
            rest.replace("|", " ").split()[0],
            rest.split("|")[1],
            rest.split("|")[2],
        )
        rows.append(
            [f"{cur} - {prev}", box, gt, v["n"], ci(v["abs_rel"]), ci(v["rmse"], 3)]
        )
    md.append(tbl(["pair", "boxes", "GT", "n", "d AbsRel [CI]", "d RMSE [CI]"], rows))
    md += [
        "",
        f"Selected: D3 gate `{D['D3_selected']['name']}`; D3 beats D2 by more than the tie margin: **{D['D3_better_than_D2_by_more_than_tie']}** -> D4 horizon source `{D['D4_horizon_source']}`. D4 config: `{json.dumps(D['D4_selected'])}`. Best geometric base for L2: **{D['base_for_L2']}** ({json.dumps({k: round(v, 4) for k, v in D['base_selection_abs_rel_z_near'].items()})}).",
        "",
    ]
    h = D["horizon"]
    md += [
        "### D3 lane horizon",
        f"Frames with a valid VP (both ego lanes, gate passed): {h['frames_with_valid_vp']:.3f}; fallback to cy: frames {h['frame_fallback_rate']:.3f}, objects {h['object_fallback_rate']:.3f}; failure reasons {json.dumps(h['reasons'])}; median(VP row - cy) = {h['median_vp_minus_cy_px']:.2f} px.",
        "",
        tbl(
            ["D3 gate", "AbsRel z_near (D3, OOF)", "frames with VP", "robust std of VP row - cy (px)"],
            [
                [
                    g["cfg"]["name"],
                    f"{g['abs_rel_z_near']:.4f}",
                    f"{g['frames_with_vp']:.3f}", f"{g['mad_vp_minus_cy_px']:.1f}",
                ]
                for g in D["D3_grid"]
            ],
        ),
        "",
        "### D4 truncation",
        f"Boxes touching the border (margin {D['D4_selected']['margin_px']} px): {D['truncation']['share_boxes_touching']:.3f}; top/bottom contact {D['truncation']['share_top_or_bottom']:.3f}.",
        tbl(
            ["rung", "AbsRel z_near, touching", "AbsRel z_near, clean"],
            [
                [
                    r,
                    f"{D['truncation']['abs_rel_z_near_touching'][r]:.4f}",
                    f"{D['truncation']['abs_rel_z_near_clean'][r]:.4f}",
                ]
                for r in ("D0", "D1", "D2", "D3", "D4")
            ],
        ),
        "",
        "D4 grid (AbsRel z_near, GT boxes):",
        tbl(
            ["margin", "infl_h", "width", "recal", "AbsRel z_near", "AbsRel df_exact"],
            [
                [
                    g["cfg"]["margin_px"],
                    g["cfg"]["infl_h"],
                    g["cfg"]["use_width"],
                    g["cfg"].get("recal"),
                    f"{g['abs_rel_z_near']:.4f}",
                    f"{g['abs_rel_df_exact']:.4f}",
                ]
                for g in D["D4_grid"]
            ],
        ),
        "",
        "## B. Tracking DEV (8 sequences, D1 ByteTrack tracks, GT = near face z of the matched GT rows)",
        f"Rows {json.dumps(T['n_rows'])}; D3 window selected {T['D3_window_selected']} frames.",
        "",
    ]
    rows = [
        [
            k.split("|")[0],
            k.split("|")[1],
            v["n"],
            f"{v['abs_rel']:.4f}",
            f"{v['rmse']:.3f}",
            f"{v['d1']:.3f}",
        ]
        for k, v in T["rungs_dev"].items()
    ]
    md.append(tbl(["rung", "rows", "n", "AbsRel", "RMSE", "delta1"], rows))
    md += [
        "",
        "Paired AbsRel delta (leakage-free tracks, bootstrap over tracks):",
        "",
        tbl(
            ["pair", "n", "d AbsRel [CI]", "d RMSE [CI]"],
            [
                [k.split("|")[0], v["n"], ci(v["abs_rel"]), ci(v["rmse"], 3)]
                for k, v in T["paired_deltas_dev_clean"].items()
            ],
        ),
    ]
    md += [
        "",
        f"D5 selected: {json.dumps({k: v for k, v in T['D5_selected'].items()})}",
        "",
    ]
    md += [
        "## C. L2 camera-invariant residual head (5-fold CV, GT boxes, base rung "
        + C["base_rung"]
        + ")",
        "",
    ]
    conds = list(C["conditions"])
    rows = []
    for n in ("D2", "base", "L1ref", "L2-norm", "L2-aug", "L2-aug-strong"):
        rows.append(
            [n] + [f"{C['table'][f'{n}|{c}|z_near']['abs_rel']:.4f}" for c in conds]
        )
    md.append(tbl(["method (AbsRel z_near)"] + conds, rows))
    md += [
        "",
        f"Selection rule: {C['selection_rule']}; robust scores {json.dumps({k: round(v, 4) for k, v in C['robust_score_mean_over_conditions'].items()})}; selected **{C['selected']}**. GPU seconds (CV) {C['gpu_seconds']}.",
        "",
    ]
    rows = [
        [k.split("|")[0], k.split("|")[1], k.split("|")[2], v["n"], ci(v["abs_rel"])]
        for k, v in C["paired"].items()
    ]
    md.append(tbl(["pair", "condition", "GT", "n", "d AbsRel [CI]"], rows))
    md += [
        "",
        f"Final (3 seeds, full train): GPU seconds {Fin['gpu_seconds_final']}, max VRAM {Fin['torch']['max_vram_gb']} GB; CPU 1-thread latency per crop: fp32 {Fin['latency']['fp32']['mean_ms']:.3f} ms, int8 backbone {Fin['latency']['int8']['mean_ms']:.3f} ms (p95 {Fin['latency']['int8']['p95_ms']:.3f}). int8 vs fp32 on train rows: {json.dumps(Fin['int8_vs_fp32_on_train_rows'])}.",
        "",
    ]
    md += ["## D. TTC on Tracking DEV (MiD x1e4, lower = better)", ""]
    g = T["T3_grid"]
    md.append(
        tbl(
            ["method", "MiD", "n", "onset delay s", "false events/h"],
            [
                [
                    m,
                    f"{g[m]['mid_mean']:.1f}",
                    g[m]["n"],
                    g[m]["onset_delay_s"],
                    f"{g[m]['false_events_per_h']:.1f}",
                ]
                for m in ("P0-box-ratio", "LS5", "EKF-h", T["T3_selected"]["name"])
            ],
        )
    )
    p = T["T3_vs_EKFh_paired"]
    md += [
        "",
        f"T3 selected `{T['T3_selected']['name']}` (rule satisfied: {T['T3_selected']['constraint_satisfied']}); paired MiD T3 - EKF-h = {p['est']:+.2f} [{p['ci95'][0]:+.2f}, {p['ci95'][1]:+.2f}] (n={p['n']}, tracks {p['n_tracks']}). KLT cue available for {T['T3_coverage_klt']['share_ok_of_cache']:.3f} of the track pairs.",
        f"T4 (HybridEKF, D4 depth) selected `{T['T4_selected']['name']}`; paired MiD vs EKF-h: all tracks {T['T4_vs_EKFh_paired_all']['est']:+.2f} [{T['T4_vs_EKFh_paired_all']['ci95'][0]:+.2f}, {T['T4_vs_EKFh_paired_all']['ci95'][1]:+.2f}], leakage-free {T['T4_vs_EKFh_paired_clean']['est']:+.2f} [{T['T4_vs_EKFh_paired_clean']['ci95'][0]:+.2f}, {T['T4_vs_EKFh_paired_clean']['ci95'][1]:+.2f}].",
        "",
        "## E. Latency, CPU 1 thread (this desktop, not a phone)",
        "",
        tbl(
            ["component", "ms", "note"],
            [
                [
                    "KLT scale / object (T3)",
                    f"{T['latency_ms']['klt_per_object']['mean']:.2f} (p95 {T['latency_ms']['klt_per_object']['p95']:.2f})",
                    T["latency_ms"]["klt_per_object"]["note"],
                ],
                [
                    "ladder D0-D4 / object, batch",
                    f"{T['latency_ms']['ladder_D0_D4_per_object']['batch_amortised_ms']:.4f}",
                    "numpy, amortised over 2000 rows",
                ],
                [
                    "ladder D0-D4 / object, single pandas call",
                    f"{T['latency_ms']['ladder_D0_D4_per_object']['single_row_pandas_call_ms']:.3f}",
                    "upper bound (pandas overhead)",
                ],
                [
                    "D5 step / object",
                    f"{T['latency_ms']['D5_step']['ms']:.4f}",
                    "HybridEKF",
                ],
                [
                    "D3 VP / frame",
                    f"{T['latency_ms']['D3_vp_per_frame']['ms']:.3f}",
                    T["latency_ms"]["D3_vp_per_frame"]["note"],
                ],
                [
                    "L2 head (int8 backbone + fp32 MLP) / crop",
                    f"{Fin['latency']['int8']['mean_ms']:.3f}",
                    "ONNX Runtime",
                ],
            ],
        ),
        "",
    ]
    (run / "results.md").write_text("\n".join(md), encoding="utf-8")
    agg = dict(
        sources=dict(depth=rel(dr), track=rel(tr), l2_cv=rel(lc), l2_final=rel(lf)),
        source_sha256={
            k: sha(p / n)
            for k, p, n in (
                ("depth", dr, "results.json"),
                ("track", tr, "results.json"),
                ("l2_cv", lc, "cv.json"),
                ("l2_final", lf, "final.json"),
            )
        },
        depth=D,
        track=T,
        l2_cv={k: v for k, v in C.items() if k != "folds"},
        l2_folds=C["folds"],
        l2_final=Fin,
    )
    (run / "results.json").write_text(
        json.dumps(agg, indent=1, allow_nan=True), encoding="utf-8"
    )
    # ---------------------------------------------------------------- draft protocol (no lock)
    try:
        commit = subprocess.run(
            ["git", "log", "-1", "--format=%H"],
            cwd=PROJECT_DIR,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except OSError:
        commit = None
    lad = dr / "ladder_params.json"
    proto = dict(
        status="DRAFT: not locked, no TEST_OPENED file; nuScenes val / KITTI Object val / B1-eval were NOT read for any value below",
        branch="exp/v12-ladder",
        code_commit_when_generated=commit,
        selection_run=rel(run),
        data=dict(
            object_train_split="protocols/split_3dop/train.txt",
            object_train_split_sha256=sha(
                PROJECT_DIR / "protocols/split_3dop/train.txt"
            ),
            gt=dict(
                primary="z_near (nearest face, outputs/20261112T141711Z_v11_gt_A1/objects.csv)",
                secondary="df_exact (same file)",
            ),
            objects_csv_sha256=sha(
                PROJECT_DIR / "outputs/20261112T141711Z_v11_gt_A1/objects.csv"
            ),
            tracking_dev_sequences=T["dev_sequences"],
            cached_detections=dict(
                model="D1 YOLOv8s ONNX",
                class_map=det_meta["class_map"],
                sha256={k: v for k, v in kl.items() if k.endswith("_det.csv")},
            ),
            cached_lanes=dict(
                model="CLRNet-R18 ONNX",
                sha256={k: v for k, v in kl.items() if k.endswith("_lane.jsonl")},
            ),
            cached_klt=dict(sha256={k: v for k, v in kl.items() if "klt" in k}),
        ),
        models=dict(
            d1_onnx=dict(path=det_meta["model"], sha256=det_meta["model_sha256"]),
            clrnet_r18_onnx=dict(
                path=lane_meta["model"], sha256=lane_meta["model_sha256"]
            ),
            l2=dict(
                seeds=Fin["seeds"],
                checkpoints=Fin["ckpt"],
                onnx=Fin["onnx"],
                selected_config=Fin["selected"],
                base_rung=Fin["base_rung"],
            ),
        ),
        ladder_params=dict(path=rel(lad), sha256=sha(lad)),
        rungs=dict(
            D0="textbook heights (config prior_fixed_h), Z = fy*H/h",
            D1="V2-M near-face height prior fitted on KITTI train (ladder_params.H1)",
            D2="FUc: D1 + ground cue (cy horizon, label-free camera offset), inverse-variance log fusion",
            D3=dict(
                desc="D2 with the lane vanishing-point horizon; NOT kept by KITTI selection"
                if not D["D3_better_than_D2_by_more_than_tie"]
                else "D2 with lane horizon",
                gate=D["D3_selected"],
                temporal_window_frames=T["D3_window_selected"],
                max_age_frames=15,
                fallback=f"cy; frame fallback rate (Object train) {D['horizon']['frame_fallback_rate']:.4f}",
            ),
            D4=dict(config=D["D4_selected"], horizon_source=D["D4_horizon_source"]),
            D5=dict(
                desc="HybridEKF on ln Z with the D4 depth",
                **T["D5_selected"],
                ekf=T["ekf_params"],
            ),
            L2=dict(
                selected=C["selected"],
                base_rung=C["base_rung"],
                cv_robust_scores=C["robust_score_mean_over_conditions"],
            ),
            T3=dict(
                desc="MultiCueEKF with the KLT scale cue",
                **{k: v for k, v in T["T3_selected"].items() if k != "p"},
            ),
            T4=dict(
                desc="HybridEKF with D4 depth (configuration only)", **T["T4_selected"]
            ),
        ),
        acceptance_rule="plan: KITTI delta CI < 0 AND nuScenes delta CI upper bound < +0.005 AbsRel / +5 MiD; applied later, once, in the locked run",
        bootstrap=dict(
            unit="KITTI: dHash cluster (Object) / GT track (Tracking); nuScenes: scene",
            seed=17,
            n=2000,
        ),
        latency_ms_cpu_1thread=dict(
            l2_head_int8=Fin["latency"]["int8"],
            l2_head_fp32=Fin["latency"]["fp32"],
            **T["latency_ms"],
        ),
        gpu=dict(
            l2_cv_seconds=C["gpu_seconds"],
            l2_final_seconds=Fin["gpu_seconds_final"],
            max_vram_gb=Fin["torch"]["max_vram_gb"],
        ),
    )
    pp = PROJECT_DIR / "protocols" / "protocol_v12_draft.json"
    pp.write_text(json.dumps(proto, indent=1, allow_nan=True), encoding="utf-8")
    print("wrote", run, pp)


if __name__ == "__main__":
    main()
