# -*- coding: utf-8 -*-
"""P1: Read-only A22 suppress gate-trace for ep006_PED under reinfer overlay.

Compares A22 vs A23 (always-inject) and logs per-frame size-prior TTC vs thr/min_ttc.
Does not mutate A22 defaults or reaction/brake.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(r"D:\wt_ttc_proof")
sys.path.insert(0, str(ROOT / "Phân chia" / "Integration_Triet_Khang" / "machine" / "exp"))

from ttc_proof import rules as rules_mod  # noqa: E402
from ttc_proof.counterfactual import load_a_curve, predict_outcome  # noqa: E402
from ttc_proof.rules import (  # noqa: E402
    _PED_BROAD,
    _episode_has_person_risk,
    _force_person_ego_bins,
    _inject_size_prior_person_risk,
    _load_runtime,
    _nearest_person_row,
    _person_range_m,
    _person_risk_late_only,
    _remap_runtime_person_gc,
    first_warning,
    find_stem,
    jl,
)
from fcw_scale import FcwScale  # noqa: E402

TTC = ROOT / "docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof"
RIE = TTC / "results/rie_v2"
EP = "ep006_PED_ClearNoon_30kmh_0011"
GT_JL = Path(
    r"D:\adas_rtx4060\ttc_proof\data\crash_v2_20261016\pass2\crash_test_ped_v1_p2_sys_b1.0\frames.jsonl"
)
CF = json.loads((RIE / "ped_reinfer_cf_merge_v1.json").read_text(encoding="utf-8-sig"))
RUN_DIR = Path(next(e["run_dir"] for e in CF["episodes"] if e["episode"] == EP))
REACTION, BRAKE = 1.2, 1.0
THR, THR_SIZE, MIN_TTC, DEBOUNCE, WARM_S = 3.5, 5.0, 2.2, 2, 2.0


def load_gt(ep: str) -> list[dict]:
    rows = []
    for ln in GT_JL.read_text(encoding="utf-8").splitlines():
        o = json.loads(ln)
        if o.get("episode") == ep:
            rows.append(o)
    return sorted(rows, key=lambda r: r["t_s"])


def count_person_dets(run_dir: Path) -> dict:
    tf = find_stem(run_dir / "parallel", "track_frames") or find_stem(run_dir, "track_frames")
    n_frames = 0
    n_ped = 0
    heights = []
    for t in jl(tf):
        n_frames += 1
        for d in t.get("detections") or []:
            bc = str(d.get("broad_class") or "").lower()
            lab = str(d.get("label") or "").lower()
            if bc in _PED_BROAD or lab in ("person", "pedestrian", "rider"):
                n_ped += 1
                bb = d.get("bbox_xyxy_px") or []
                if len(bb) >= 4:
                    heights.append(float(bb[3]) - float(bb[1]))
    return {
        "n_track_frames": n_frames,
        "n_ped_dets": n_ped,
        "bbox_h_px": {
            "n": len(heights),
            "min": min(heights) if heights else None,
            "max": max(heights) if heights else None,
            "mean": (sum(heights) / len(heights)) if heights else None,
        },
    }


def inject_gate(risk, gt_by) -> dict:
    has = _episode_has_person_risk(risk)
    late = _person_risk_late_only(risk, gt_by, min_ttc=MIN_TTC) if has else None
    will_inject = (not has) or bool(late)
    return {
        "episode_has_person_risk": has,
        "person_risk_late_only": late,
        "a22_will_inject_size_prior": will_inject,
        "a23_always_inject": True,
    }


def trace_arm(arm: str, gt_rows: list[dict], run_dir: Path) -> dict:
    tracks, risk, asg = _load_runtime(run_dir)
    risk = _remap_runtime_person_gc(risk)
    gt_by = {r["frame_id"]: r for r in gt_rows}
    gate = inject_gate(risk, gt_by)
    if arm == "A23" or gate["a22_will_inject_size_prior"]:
        risk = _inject_size_prior_person_risk(run_dir, risk)
        inject_mode = "arm_default_injected"
    else:
        inject_mode = "arm_default_skipped"

    f = FcwScale(threshold_s=THR, debounce=DEBOUNCE, lead_source="lane+corridor-strict")
    k_streak = 0
    frames = []
    n_ok_k = 0
    n_ttc_ge_thr = 0
    n_ttc_lt_min = 0
    n_no_ttc = 0
    n_phase_cross = 0
    n_size_prior = 0
    first_warn_t = None
    for t in tracks:
        fid = t["frame_id"]
        g = gt_by.get(fid)
        t_s = float(g["t_s"]) if g else None
        rows = risk.get(fid, [])
        bins = _force_person_ego_bins(asg.get(fid), rows)
        o = f.update(fid, int(t["timestamp_ns"]), t, rows, corridor_bins=bins)
        warn_fcw = bool(o["warning"]) and (
            o.get("ttc_scale_s") is None or float(o["ttc_scale_s"]) >= MIN_TTC
        )
        ttc_k = None
        thr_use = THR
        size_prior = False
        rng = None
        ego = None
        phase = g.get("phase") if g else None
        if g is not None and phase == "cross":
            n_phase_cross += 1
            ld = _nearest_person_row(rows)
            if ld is not None:
                fused = ld.get("fused") or {}
                rng = fused.get("range_longitudinal_m")
                if rng is None:
                    rng = _person_range_m(ld)
                ego = g.get("gt_speed_mps")
                if rng is not None and ego is not None and float(ego) > 0.5:
                    ttc_k = float(rng) / float(ego)
                if "SIZE_PRIOR_INJECT" in (fused.get("reason_codes") or []):
                    thr_use = THR_SIZE
                    size_prior = True
                    n_size_prior += 1
        if ttc_k is None:
            n_no_ttc += 1
            band = "no_ttc"
        elif ttc_k >= thr_use:
            n_ttc_ge_thr += 1
            band = "ttc_ge_thr_use"
        elif ttc_k < MIN_TTC:
            n_ttc_lt_min += 1
            band = "ttc_lt_min_ttc"
        else:
            band = "in_band"
        ok_k = ttc_k is not None and ttc_k < thr_use and ttc_k >= MIN_TTC
        if ok_k:
            n_ok_k += 1
            k_streak += 1
        else:
            k_streak = 0
        final = bool(warn_fcw or (k_streak >= max(1, int(DEBOUNCE))))
        if final and t_s is not None and t_s >= WARM_S and first_warn_t is None:
            first_warn_t = t_s
        frames.append(
            {
                "frame_id": fid,
                "t_s": t_s,
                "phase": phase,
                "ttc_k": ttc_k,
                "thr_use": thr_use,
                "size_prior": size_prior,
                "band": band,
                "ok_k": ok_k,
                "k_streak": k_streak,
                "warn_fcw": warn_fcw,
                "ttc_scale_s": o.get("ttc_scale_s"),
                "final_warn": final,
                "rng_m": rng,
                "ego_mps": ego,
            }
        )

    keep = []
    for i, fr in enumerate(frames):
        if (
            fr["ok_k"]
            or fr["final_warn"]
            or fr["band"] == "in_band"
            or i == 0
            or i == len(frames) - 1
            or (fr["t_s"] is not None and abs(fr["t_s"] - 2.0) < 0.05)
            or i % 15 == 0
        ):
            keep.append(fr)

    return {
        "arm": arm,
        "inject_mode": inject_mode,
        "inject_gate": gate,
        "first_warn_t_s": first_warn_t,
        "counts": {
            "n_frames": len(frames),
            "n_phase_cross": n_phase_cross,
            "n_size_prior_rows_used": n_size_prior,
            "n_ok_k": n_ok_k,
            "n_ttc_ge_thr_use": n_ttc_ge_thr,
            "n_ttc_lt_min_ttc": n_ttc_lt_min,
            "n_no_ttc_on_cross_or_other": n_no_ttc,
        },
        "frames_sampled": keep,
    }


def thr_size_counterfactual(gt_rows, run_dir, thr_sizes=(4.0, 4.5, 5.0, 5.5, 6.0, 7.0, 8.0, 10.0, 12.0)) -> list[dict]:
    out = []
    curve = load_a_curve()
    for ts in thr_sizes:
        rules_mod._THR_SIZE_OVERRIDE = float(ts)
        tw = first_warning("A22", gt_rows, run_dir, debounce=DEBOUNCE, warm_s=WARM_S)
        tw23 = first_warning("A23", gt_rows, run_dir, debounce=DEBOUNCE, warm_s=WARM_S)
        oc = predict_outcome(gt_rows, tw, reaction_s=REACTION, brake=BRAKE, a_curve=curve)
        oc23 = predict_outcome(gt_rows, tw23, reaction_s=REACTION, brake=BRAKE, a_curve=curve)
        out.append(
            {
                "thr_size": ts,
                "A22_t_warn_s": tw,
                "A22_avoided": bool(oc.get("avoided")),
                "A23_t_warn_s": tw23,
                "A23_avoided": bool(oc23.get("avoided")),
            }
        )
    rules_mod._THR_SIZE_OVERRIDE = None
    return out


def always_inject_cf(gt_rows, run_dir) -> dict:
    curve = load_a_curve()
    rules_mod._THR_SIZE_OVERRIDE = None
    tw22 = first_warning("A22", gt_rows, run_dir, debounce=DEBOUNCE, warm_s=WARM_S)
    tw23 = first_warning("A23", gt_rows, run_dir, debounce=DEBOUNCE, warm_s=WARM_S)
    oc22 = predict_outcome(gt_rows, tw22, reaction_s=REACTION, brake=BRAKE, a_curve=curve)
    oc23 = predict_outcome(gt_rows, tw23, reaction_s=REACTION, brake=BRAKE, a_curve=curve)
    return {
        "A22_t_warn_s": tw22,
        "A22_avoided": bool(oc22.get("avoided")),
        "A22_outcome": oc22.get("outcome"),
        "A23_t_warn_s": tw23,
        "A23_avoided": bool(oc23.get("avoided")),
        "A23_outcome": oc23.get("outcome"),
        "opens_under_always_inject": bool(oc23.get("avoided")) and not bool(oc22.get("avoided")),
    }


def classify_mechanism(trace_a22, a22_vs_a23, thr_cf) -> dict:
    gate = trace_a22["inject_gate"]
    counts = trace_a22["counts"]
    hyps = []

    if counts["n_ttc_ge_thr_use"] > 0 and counts["n_ok_k"] == 0 and any(
        r["thr_size"] > THR_SIZE and (r["A22_avoided"] or r["A23_avoided"]) for r in thr_cf
    ):
        hyps.append(
            {
                "id": "H1_thr_size",
                "supported": True,
                "note": "TTCs sit above thr_size=5; larger thr_size opens warn/CF",
            }
        )
    elif counts["n_ok_k"] == 0 and counts["n_ttc_ge_thr_use"] > 0:
        hyps.append(
            {
                "id": "H1_thr_size",
                "supported": "partial",
                "note": "Many ttc_ge_thr_use but thr_size sweep did not open CF under A22",
            }
        )
    else:
        hyps.append({"id": "H1_thr_size", "supported": False, "note": "not primary"})

    if a22_vs_a23["opens_under_always_inject"]:
        hyps.append(
            {
                "id": "H2_inject_gate",
                "supported": True,
                "note": "A23 always-inject opens CF while A22 does not",
            }
        )
    elif not gate["a22_will_inject_size_prior"]:
        hyps.append(
            {
                "id": "H2_inject_gate",
                "supported": True,
                "note": "A22 inject skipped (person risk present and not late-only)",
            }
        )
    else:
        hyps.append(
            {
                "id": "H2_inject_gate",
                "supported": False,
                "note": f"A22 injects={gate['a22_will_inject_size_prior']}; A23 does not uniquely open",
            }
        )

    if counts["n_ok_k"] == 0 and counts["n_ttc_lt_min_ttc"] > 0 and counts["n_ttc_ge_thr_use"] == 0:
        hyps.append(
            {
                "id": "H3_ttc_band",
                "supported": True,
                "note": "All size TTCs < min_ttc=2.2 (too late for A22 band)",
            }
        )
    elif counts["n_ok_k"] == 0 and not any(r["A22_avoided"] or r["A23_avoided"] for r in thr_cf):
        hyps.append(
            {
                "id": "H3_ttc_band",
                "supported": True,
                "note": "No thr_size opens CF; geometry/timing residual under reaction=1.2",
            }
        )
    else:
        hyps.append({"id": "H3_ttc_band", "supported": False, "note": "see other hyps"})

    hyps.append(
        {
            "id": "H4_track_class",
            "supported": counts["n_size_prior_rows_used"] == 0 and counts["n_phase_cross"] > 0,
            "note": (
                "size_prior rows used on cross"
                if counts["n_size_prior_rows_used"]
                else "no size-prior consumed on cross"
            ),
        }
    )

    supported = [h for h in hyps if h["supported"] is True]
    single_knob = None
    if len(supported) == 1 and supported[0]["id"] == "H1_thr_size":
        for r in thr_cf:
            if r["A22_avoided"]:
                single_knob = {
                    "name": "thr_size",
                    "from": THR_SIZE,
                    "to": r["thr_size"],
                    "arm_proposal": "A24=A22+thr_size",
                }
                break
    elif len(supported) == 1 and supported[0]["id"] == "H2_inject_gate":
        single_knob = {
            "name": "always_inject_size_prior",
            "from": "late_only_or_empty",
            "to": "always_on_PED",
            "arm_proposal": "A24=A22+always_inject (A23-like inject; thr_size=5)",
        }

    return {
        "hypotheses": hyps,
        "supported_true": [h["id"] for h in supported],
        "single_knob": single_knob,
        "decision_rule": (
            "P2a_A24" if single_knob is not None else "P2b_seal_residual_Established_miss"
        ),
    }


def main():
    assert RUN_DIR.exists(), RUN_DIR
    gt = load_gt(EP)
    det_stats = count_person_dets(RUN_DIR)
    trace_a22 = trace_arm("A22", gt, RUN_DIR)
    trace_a23 = trace_arm("A23", gt, RUN_DIR)
    a22_vs_a23 = always_inject_cf(gt, RUN_DIR)
    thr_cf = thr_size_counterfactual(gt, RUN_DIR)
    mech = classify_mechanism(trace_a22, a22_vs_a23, thr_cf)
    cf_ep = next(e for e in CF["episodes"] if e["episode"] == EP)
    raw = cf_ep.get("cf_at_raw_reinfer_warn")

    out = {
        "schema": "ep006-a22-suppress-trace-v1",
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "question": (
            "Why does A22 emit no warn on ep006_PED under reinfer overlay while "
            "hypothetical warn@2.0s would avoid under reaction=1.2?"
        ),
        "episode": EP,
        "run_dir": str(RUN_DIR),
        "deploy_lock": {"arm": "A22", "reaction_s": REACTION, "brake": BRAKE},
        "frozen": {
            "thr": THR,
            "thr_size": THR_SIZE,
            "min_ttc": MIN_TTC,
            "debounce": DEBOUNCE,
            "warm_s": WARM_S,
        },
        "det_stats": det_stats,
        "cf_merge_ref": {
            "A22_t_warn_s": cf_ep.get("A22_t_warn_s"),
            "cf_at_1.2": cf_ep.get("cf_at_1.2"),
            "cf_at_raw_reinfer_warn": raw,
            "note": "raw_reinfer_warn is hypothetical max(warm_s, first_det), not an arm onset",
        },
        "trace_A22": {k: v for k, v in trace_a22.items() if k != "frames_sampled"},
        "trace_A22_frames_sampled": trace_a22["frames_sampled"],
        "trace_A23": {k: v for k, v in trace_a23.items() if k != "frames_sampled"},
        "a22_vs_a23": a22_vs_a23,
        "thr_size_counterfactual": thr_cf,
        "mechanism": mech,
        "strength": "Moderate (single regen episode mechanism trace)",
    }
    path = RIE / "ep006_a22_suppress_trace_v1.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "decision_rule": mech["decision_rule"],
                "single_knob": mech["single_knob"],
                "supported": mech["supported_true"],
                "a22_vs_a23": a22_vs_a23,
                "thr_cf_open": [r for r in thr_cf if r["A22_avoided"] or r["A23_avoided"]],
                "counts_A22": trace_a22["counts"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    print("wrote", path)


if __name__ == "__main__":
    main()
