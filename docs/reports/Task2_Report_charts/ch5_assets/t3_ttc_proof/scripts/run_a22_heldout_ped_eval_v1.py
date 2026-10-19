# -*- coding: utf-8 -*-
"""Held-out epH* FCW eval under locked A22@1.2 (schema-compatible regen; Disclose/Moderate)."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(r"D:\wt_ttc_proof")
sys.path.insert(0, str(ROOT / "Phân chia" / "Integration_Triet_Khang" / "machine" / "exp"))

from ttc_proof.counterfactual import load_a_curve, predict_outcome  # noqa: E402
from ttc_proof.rules import first_warning  # noqa: E402
from ttc_proof.stats import clopper_pearson, paired_binary_mcnemar  # noqa: E402

TTC = ROOT / "docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof"
RIE = TTC / "results" / "rie_v2"
HELDOUT = Path(r"D:\adas_rtx4060\ttc_proof\data\crash_v2_20261016\optional\capture_ped_heldout_v1")
GT_JL = HELDOUT / "frames_heldout_v1.jsonl"
FRAMES = HELDOUT / "frames"
WORK = Path(r"D:\adas_rtx4060\ttc_proof\work\heldout_ped_eval_v1")
WEIGHTS = Path(r"D:\adas_rtx4060\yolov10s_det\yolov10s_best.pt")
FT_WEIGHTS = Path(
    r"D:\adas_rtx4060\ttc_proof\work\ped_train_v1\runs\yolov10s_pedfinetune_seed17\weights\best.pt"
)

REACTION, BRAKE, THR, DEBOUNCE = 1.2, 1.0, 3.5, 1
CONF, IMGSZ = 0.01, 960
FX, H_PERSON = 640.0, 1.7
FY, CY, CAM_H = 640.0, 360.0, 1.5


def load_gt_by_ep() -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for ln in GT_JL.read_text(encoding="utf-8").splitlines():
        o = json.loads(ln)
        out.setdefault(o["episode"], []).append(o)
    for ep in out:
        out[ep] = sorted(out[ep], key=lambda r: r["t_s"])
    return out


def size_range_m(bb: list[float]) -> float | None:
    h = float(bb[3]) - float(bb[1])
    if h < 5.0:
        return None
    return FX * H_PERSON / h


def contact_range_m(bb: list[float]) -> float | None:
    y = float(bb[3])
    denom = y - CY
    if denom <= 1.0:
        return None
    return CAM_H * FY / denom


def build_runtime(
    ep: str, gt: list[dict], model: YOLO, *, work_name: str | None = None
) -> tuple[Path, dict]:
    run = WORK / (work_name or ep)
    par = run / "parallel"
    par.mkdir(parents=True, exist_ok=True)
    tf_path = par / "track_frames.jsonl"
    rf_path = par / "track_range_risk.jsonl"

    n_ped_frames = 0
    n_dets = 0
    with tf_path.open("w", encoding="utf-8") as ftf, rf_path.open("w", encoding="utf-8") as frf:
        for g in gt:
            fid = g["frame_id"]
            try:
                idx = int(fid.rsplit("_", 1)[-1])
            except ValueError:
                idx = int(round(float(g["t_s"]) * 10))
            if g.get("frame_file"):
                jp = HELDOUT / g["frame_file"]
            else:
                jp = FRAMES / ep / f"{idx:06d}.jpg"
            dets: list[dict] = []
            if jp.exists():
                pred = model.predict(str(jp), conf=CONF, imgsz=IMGSZ, verbose=False)[0]
                names = pred.names
                ped_ids = {
                    i for i, n in names.items() if str(n).lower() in ("person", "pedestrian", "rider")
                }
                tid = 1000
                if pred.boxes is not None and len(pred.boxes):
                    xyxy = pred.boxes.xyxy.cpu().tolist()
                    cls = pred.boxes.cls.cpu().tolist()
                    confs = pred.boxes.conf.cpu().tolist()
                    added = False
                    for box, c, cf in zip(xyxy, cls, confs):
                        if int(c) not in ped_ids:
                            continue
                        bb = [float(x) for x in box]
                        dets.append(
                            {
                                "track_id": str(tid),
                                "class_id": int(c),
                                "label": names[int(c)],
                                "broad_class": "person",
                                "confidence": float(cf),
                                "bbox_xyxy_px": bb,
                                "contact_point_px": [(bb[0] + bb[2]) * 0.5, bb[3]],
                            }
                        )
                        zs = size_range_m(bb)
                        zg = contact_range_m(bb)
                        z = zs if zs is not None else zg
                        if z is not None:
                            frf.write(
                                json.dumps(
                                    {
                                        "frame_id": fid,
                                        "broad_class": "person",
                                        "track_id": str(tid),
                                        "fused": {
                                            "range_longitudinal_m": float(z),
                                            "range_sigma_m": abs(float(z)) * 0.25,
                                            "valid_cues": ["size_prior"],
                                            "reason_codes": ["HELDOUT_SIZE_PRIOR"],
                                        },
                                        "cues": {
                                            "size": {"value_m": zs, "prior": f"H_person_{H_PERSON}"},
                                            "ground_contact": {"value_m": zg},
                                        },
                                        "risk": {
                                            "in_ego_path": True,
                                            "level": "unknown",
                                            "presentation": "ON",
                                        },
                                        "ttc": {"ttc_seconds": None},
                                    },
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )
                        tid += 1
                        n_dets += 1
                        added = True
                    if added:
                        n_ped_frames += 1
            track = {
                "schema": "track-frame-v1",
                "frame_id": fid,
                "timestamp_ns": int(float(g["t_s"]) * 1e9),
                "image_wh": [1280, 720],
                "source": {"sequence_id": ep, "frame_index": idx},
                "model": {"model_id": "yolov10s_heldout_eval", "task": "detect"},
                "detections": dets,
            }
            ftf.write(json.dumps(track, ensure_ascii=False) + "\n")

    return run, {"n_ped_frames": n_ped_frames, "n_dets": n_dets, "run_dir": str(run)}


def summarize(per: list[dict], arm_a: str, arm_b: str) -> dict:
    a = [bool(r[arm_a]) for r in per]
    b = [bool(r[arm_b]) for r in per]
    n = len(a)
    help_n = sum(1 for x, y in zip(a, b) if (not x) and y)
    hurt_n = sum(1 for x, y in zip(a, b) if x and (not y))
    return {
        "summary": {
            arm_a: {
                "n": n,
                "avoided": sum(a),
                "rate": (sum(a) / n if n else 0.0),
                "ci95": list(clopper_pearson(sum(a), n)),
            },
            arm_b: {
                "n": n,
                "avoided": sum(b),
                "rate": (sum(b) / n if n else 0.0),
                "ci95": list(clopper_pearson(sum(b), n)),
            },
        },
        "metrics": {f"help_vs_{arm_a}": help_n, f"hurt_vs_{arm_a}": hurt_n},
        "paired": paired_binary_mcnemar(a, b),
    }


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    gt_by = load_gt_by_ep()
    eps = sorted(gt_by.keys())
    assert len(eps) == 12, f"expected 12 heldout eps, got {len(eps)}"

    model = YOLO(str(WEIGHTS))
    a_curve = load_a_curve(brake=BRAKE)
    per: list[dict] = []
    build_meta: dict[str, dict] = {}

    for ep in eps:
        gt = gt_by[ep]
        run, meta = build_runtime(ep, gt, model)
        build_meta[ep] = meta
        rec: dict = {"episode": ep, "n_frames": len(gt)}
        for arm in ("A4", "A22"):
            tw = first_warning(arm, gt, run, threshold=THR, debounce=DEBOUNCE)
            oc = predict_outcome(gt, tw, reaction_s=REACTION, brake=BRAKE, a_curve=a_curve)
            rec[arm] = bool(oc.get("avoided"))
            rec[f"{arm}_t_warn_s"] = tw
            rec[f"{arm}_outcome"] = oc.get("outcome")
        per.append(rec)
        print(
            ep,
            "A4",
            rec["A4"],
            "t",
            rec["A4_t_warn_s"],
            "A22",
            rec["A22"],
            "t",
            rec["A22_t_warn_s"],
            "ped_frames",
            meta["n_ped_frames"],
            flush=True,
        )

    secondary = None
    if FT_WEIGHTS.exists():
        model_ft = YOLO(str(FT_WEIGHTS))
        per_ft = []
        for ep in eps:
            gt = gt_by[ep]
            run_ft, _ = build_runtime(ep, gt, model_ft, work_name=ep + "__ft")
            tw = first_warning("A22", gt, run_ft, threshold=THR, debounce=DEBOUNCE)
            oc = predict_outcome(gt, tw, reaction_s=REACTION, brake=BRAKE, a_curve=a_curve)
            per_ft.append({"episode": ep, "A22_ft": bool(oc.get("avoided")), "A22_ft_t_warn_s": tw})
            print(ep, "A22_ft", per_ft[-1]["A22_ft"], "t", tw, flush=True)
        by_ft = {r["episode"]: r for r in per_ft}
        for r in per:
            r.update(by_ft[r["episode"]])
        secondary = summarize(
            [{"A22": r["A22"], "A22_ft": r["A22_ft"]} for r in per], "A22", "A22_ft"
        )

    vs = summarize(per, "A4", "A22")
    rate_a4 = vs["summary"]["A4"]["rate"]
    rate_a22 = vs["summary"]["A22"]["rate"]
    help_n = vs["metrics"]["help_vs_A4"]
    hurt_n = vs["metrics"]["hurt_vs_A4"]
    gates = {
        "ped_rate_ge_A4": rate_a22 >= rate_a4,
        "ped_no_hurt_A4": hurt_n == 0,
        "n_eps_12": len(per) == 12,
    }
    lift = rate_a22 > rate_a4 and hurt_n == 0
    if all(gates.values()) and lift:
        decision = "PASS_LIFT_DISCLOSE"
        strength = "Moderate (held-out regen; Disclose only - not Strong)"
    elif all(gates.values()):
        decision = "PASS_NO_HURT_NO_LIFT_DISCLOSE"
        strength = "Moderate / Disclose (held-out regen; rate>=A4, no hurt, no lift)"
    else:
        decision = "ESTABLISHED_NEGATIVE_OR_HURT_DISCLOSE"
        strength = "Disclose / Established-negative on held-out regen (do not upgrade deploy)"

    out = {
        "schema": "a22-heldout-ped-eval-v1",
        "utc": datetime.now(timezone.utc).isoformat(),
        "question": "Under locked A22@1.2, does avoid on held-out PED regen (epH01-12) stay >= A4 without hurt?",
        "deploy_lock": {"arm": "A22", "reaction_s": REACTION, "brake": BRAKE},
        "frozen": {"thr": THR, "debounce": DEBOUNCE, "conf": CONF, "imgsz": IMGSZ},
        "weights": str(WEIGHTS),
        "corpus": {
            "root": str(HELDOUT),
            "fidelity": "schema-compatible CARLA 0.9.16 Town04 regen; not bit-identical",
            "n_episodes": len(eps),
            "episodes": eps,
        },
        "runtime_policy": {
            "mode": "synthetic_track_from_yolo_size_prior_risk",
            "note": "No sealed parallel runtime for epH*; built track_frames+risk from sealed yolov10s dets",
            "work": str(WORK),
        },
        "heldout": {
            "summary": vs["summary"],
            "metrics": vs["metrics"],
            "paired_vs_A4": vs["paired"],
            "per_episode": per,
            "build_meta": build_meta,
        },
        "secondary_finetune_A22": secondary,
        "gates": gates,
        "decision": decision,
        "strength": strength,
        "claim_ceiling": "Moderate / Disclose only - forbid Strong",
        "deploy_flip": False,
    }
    path = RIE / "a22_heldout_ped_eval_v1.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    note = f"""# A22 held-out PED eval (v1)

Updated: {out['utc']}

## Question
Under locked **A22 @ reaction_s=1.2**, does avoid on schema-compatible held-out PED regen (epH01-12) stay >= A4 without hurt?

## Verdict
| Item | Value |
|---|---|
| Decision | **{decision}** |
| Strength | {strength} |
| A4 rate | {vs['summary']['A4']['avoided']}/{vs['summary']['A4']['n']} = {rate_a4:.3f} |
| A22 rate | {vs['summary']['A22']['avoided']}/{vs['summary']['A22']['n']} = {rate_a22:.3f} |
| help / hurt vs A4 | {help_n} / {hurt_n} |
| Deploy flip | **No** (keep A22 @ 1.2) |

## Forbidden
- Strong claim from n=12 regen
- Bit-identical RGB
- Silent reaction retune

## Evidence
`results/rie_v2/a22_heldout_ped_eval_v1.json` · script `scripts/run_a22_heldout_ped_eval_v1.py`
"""
    (TTC / "A22_HELDOUT_PED_EVAL.md").write_text(note, encoding="utf-8")
    print(
        json.dumps(
            {
                "decision": decision,
                "gates": gates,
                "rate_A4": rate_a4,
                "rate_A22": rate_a22,
                "help": help_n,
                "hurt": hurt_n,
            },
            indent=2,
        )
    )
    print("wrote", path)


if __name__ == "__main__":
    main()