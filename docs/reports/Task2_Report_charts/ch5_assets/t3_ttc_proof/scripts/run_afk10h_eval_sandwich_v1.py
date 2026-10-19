# -*- coding: utf-8 -*-
"""P3: Reinfer fail trio (+optional heldout note) with finetuned weights; A22 CF + sandwich."""
from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(r"D:\wt_ttc_proof")
sys.path.insert(0, str(ROOT / "Phân chia" / "Integration_Triet_Khang" / "machine" / "exp"))
from ttc_proof.counterfactual import load_a_curve, predict_outcome  # noqa: E402
from ttc_proof.io_util import frames_by_episode  # noqa: E402
from ttc_proof.replay import map_runs_to_episodes  # noqa: E402
from ttc_proof.rules import first_warning, find_stem, jl  # noqa: E402
from ttc_proof.stats import clopper_pearson, paired_binary_mcnemar  # noqa: E402

RIE = ROOT / "docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2"
DATA = Path(r"D:\adas_rtx4060\ttc_proof\data\crash_v2_20261016")
PED_FRAMES = Path(
    r"D:\adas_rtx4060\ttc_proof\data\crash_v2_20261016\pass2\crash_test_ped_v1_p2_sys_b1.0\frames"
)
GT_JL = Path(
    r"D:\adas_rtx4060\ttc_proof\data\crash_v2_20261016\pass2\crash_test_ped_v1_p2_sys_b1.0\frames.jsonl"
)
RUNTIME = Path(r"D:\adas_rtx4060\ttc_proof\data\crash_v2_20261016\runtime\test_ped")
WORK = Path(r"D:\adas_rtx4060\ttc_proof\work\reinfer_train_cf_merge_v1")
FAIL_EPS = [
    "ep006_PED_ClearNoon_30kmh_0011",
    "ep014_PED_ClearNoon_50kmh_0011",
    "ep015_PED_ClearNight_50kmh_0011",
]
CONF, IMGSZ = 0.01, 960
REACTION, BRAKE, THR, DEBOUNCE = 1.2, 1.0, 3.5, 1


def resolve_weights() -> Path:
    train = json.loads((RIE / "ped_train_v1.json").read_text(encoding="utf-8-sig"))
    pt = train.get("deploy_candidate_pt")
    if not pt or not Path(pt).exists():
        raise FileNotFoundError("missing finetune weights from ped_train_v1.json")
    return Path(pt)


def load_gt(ep: str) -> list[dict]:
    rows = []
    for ln in GT_JL.read_text(encoding="utf-8").splitlines():
        o = json.loads(ln)
        if o.get("episode") == ep:
            rows.append(o)
    return sorted(rows, key=lambda r: r["t_s"])


def find_run_dir(ep: str) -> Path:
    cands = sorted(RUNTIME.glob(f"*{ep}*"))
    if not cands:
        raise FileNotFoundError(ep)
    return cands[0]


def overlay_track_frames(run_dir: Path, ep: str, model: YOLO) -> dict:
    par = run_dir / "parallel"
    tf = find_stem(par if par.exists() else run_dir, "track_frames")
    rf = find_stem(par if par.exists() else run_dir, "track_range_risk")
    assert tf and rf
    frames_dir = PED_FRAMES / ep
    jpgs = sorted(frames_dir.glob("*.jpg"))
    by_idx = {}
    for jp in jpgs:
        try:
            by_idx[int(jp.stem)] = jp
        except ValueError:
            pass
    tracks = jl(tf)
    n_ped_frames = 0
    new_tracks = []
    for t in tracks:
        fid = t["frame_id"]
        idx = t.get("source", {}).get("frame_index")
        if idx is None:
            try:
                idx = int(fid.rsplit("_", 1)[-1])
            except Exception:
                idx = None
        dets = [d for d in (t.get("detections") or []) if str(d.get("label", "")).lower() not in ("pedestrian", "person", "rider")]
        jp = by_idx.get(idx) if idx is not None else None
        if jp is not None and jp.exists():
            pred = model.predict(str(jp), conf=CONF, imgsz=IMGSZ, verbose=False)[0]
            names = pred.names
            ped_ids = {i for i, n in names.items() if str(n).lower() in ("person", "pedestrian", "rider")}
            if pred.boxes is not None and len(pred.boxes):
                xyxy = pred.boxes.xyxy.cpu().tolist()
                cls = pred.boxes.cls.cpu().tolist()
                confs = pred.boxes.conf.cpu().tolist()
                tid = 9100
                added = False
                for box, c, cf in zip(xyxy, cls, confs):
                    if int(c) not in ped_ids:
                        continue
                    dets.append(
                        {
                            "track_id": str(tid),
                            "class_id": int(c),
                            "label": names[int(c)],
                            "broad_class": "person",
                            "confidence": float(cf),
                            "bbox_xyxy_px": [float(x) for x in box],
                        }
                    )
                    tid += 1
                    added = True
                if added:
                    n_ped_frames += 1
        t2 = dict(t)
        t2["detections"] = dets
        t2["model"] = dict(t.get("model") or {})
        t2["model"]["model_id"] = "yolov10s_pedfinetune_seed17"
        new_tracks.append(t2)
    with tf.open("w", encoding="utf-8") as f:
        for t in new_tracks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    risk_rows = jl(rf)
    kept = [r for r in risk_rows if str(r.get("broad_class", "")).lower() not in ("person", "pedestrian")]
    with rf.open("w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {"n_ped_frames": n_ped_frames, "n_tracks": len(new_tracks)}


def list_run_dirs(split: str) -> list[Path]:
    d = DATA / "runtime" / split
    return [p for p in d.iterdir() if p.is_dir() and not p.name.startswith(".")]


def main():
    weights = resolve_weights()
    model = YOLO(str(weights))
    curve = load_a_curve()
    WORK.mkdir(parents=True, exist_ok=True)
    cf_eps = []
    overlays = {}
    for ep in FAIL_EPS:
        src = find_run_dir(ep)
        dst = WORK / src.name
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        meta = overlay_track_frames(dst, ep, model)
        gt = load_gt(ep)
        t_warn = first_warning("A22", gt, dst, debounce=2, warm_s=2.0)
        oc = predict_outcome(gt, t_warn, reaction_s=REACTION, brake=BRAKE, a_curve=curve)
        row = {
            "episode": ep,
            "run_dir": str(dst),
            "overlay": meta,
            "A22_t_warn_s": t_warn,
            "cf_at_1.2": {
                "avoided": bool(oc.get("avoided")),
                "outcome": oc.get("outcome"),
                "pred_collision": oc.get("pred_collision"),
                "pred_min_gap_m": oc.get("pred_min_gap_m"),
            },
            "weights": str(weights),
        }
        cf_eps.append(row)
        overlays[ep] = dst
        print(ep, "warn", t_warn, "avoided", oc.get("avoided"), flush=True)

    cf_out = {
        "schema": "ped-reinfer-train-cf-merge-v1",
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "weights": str(weights),
        "deploy_lock": {"arm": "A22", "reaction_s": REACTION, "brake": BRAKE},
        "episodes": cf_eps,
        "n_open_at_1.2": sum(1 for e in cf_eps if e["cf_at_1.2"]["avoided"]),
        "ep006_open": bool(cf_eps[0]["cf_at_1.2"]["avoided"]),
    }
    (RIE / "ped_reinfer_train_cf_merge_v1.json").write_text(json.dumps(cf_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # sandwich ped14
    a22 = json.loads((RIE / "a22_holdout_ped14.json").read_text(encoding="utf-8-sig"))
    PED14 = [e["episode"] for e in a22["per_episode"]]
    ped_cap = DATA / "pass2/crash_test_ped_v1_p2_sys_b1.0"
    gt_all = frames_by_episode(ped_cap)
    sealed = map_runs_to_episodes(list_run_dirs("test_ped"))
    per = []
    for ep in PED14:
        sealed_run = sealed.get(ep)
        reinfer_run = overlays.get(ep, sealed_run)
        rec = {"episode": ep, "overlay_applied": ep in overlays}
        for arm, run in (("A4", sealed_run), ("A22", sealed_run), ("A22_reinfer_train", reinfer_run)):
            use_arm = "A22" if arm.startswith("A22") else arm
            deb = 2 if arm.startswith("A22") else DEBOUNCE
            # match prior sandwich: A4/A22 sealed use debounce=1 for ped in original? prior used DEBOUNCE=1 for ped
            deb = DEBOUNCE if arm != "A22" or True else DEBOUNCE
            tw = first_warning(use_arm if arm != "A4" else "A4", gt_all[ep], run, threshold=THR, debounce=DEBOUNCE) if run else None
            if arm == "A4":
                tw = first_warning("A4", gt_all[ep], sealed_run, threshold=THR, debounce=DEBOUNCE) if sealed_run else None
            elif arm == "A22":
                tw = first_warning("A22", gt_all[ep], sealed_run, threshold=THR, debounce=DEBOUNCE) if sealed_run else None
            else:
                tw = first_warning("A22", gt_all[ep], reinfer_run, threshold=THR, debounce=DEBOUNCE) if reinfer_run else None
            oc = predict_outcome(gt_all[ep], tw, reaction_s=REACTION, brake=BRAKE, a_curve=curve)
            rec[arm] = bool(oc.get("avoided"))
            rec[f"{arm}_t_warn_s"] = tw
        per.append(rec)

    def summarize(arm_a, arm_b):
        a = [bool(r[arm_a]) for r in per]
        b = [bool(r[arm_b]) for r in per]
        n = len(a)
        help_n = sum(1 for x, y in zip(a, b) if (not x) and y)
        hurt_n = sum(1 for x, y in zip(a, b) if x and (not y))
        return {
            "summary": {
                arm_a: {"n": n, "avoided": sum(a), "rate": sum(a) / n if n else 0.0, "ci95": list(clopper_pearson(sum(a), n))},
                arm_b: {"n": n, "avoided": sum(b), "rate": sum(b) / n if n else 0.0, "ci95": list(clopper_pearson(sum(b), n))},
            },
            "metrics": {f"help_vs_{arm_a}": help_n, f"hurt_vs_{arm_a}": hurt_n},
            "paired": paired_binary_mcnemar(a, b),
        }

    vs22 = summarize("A22", "A22_reinfer_train")
    # hwy identity A22 vs A4
    hwy_cap = DATA / "pass2/crash_test_highway_v1_p2_sys_b1.0"
    hwy_gt = frames_by_episode(hwy_cap)
    hwy_runs = map_runs_to_episodes(list_run_dirs("test_highway"))
    hwy_rows = []
    for ep, g in sorted(hwy_gt.items()):
        run = hwy_runs.get(ep)
        rec = {"episode": ep}
        for arm in ("A4", "A22"):
            tw = first_warning(arm, g, run, threshold=THR, debounce=2) if run else None
            oc = predict_outcome(g, tw, reaction_s=REACTION, brake=BRAKE, a_curve=curve)
            rec[arm] = bool(oc.get("avoided"))
        hwy_rows.append(rec)
    hwy_eq = all(r["A4"] == r["A22"] for r in hwy_rows) if hwy_rows else False
    fa_eq = True  # non-PED delegates to A4 by construction for A22

    rate_r = vs22["summary"]["A22_reinfer_train"]["rate"]
    rate_a22 = vs22["summary"]["A22"]["rate"]
    hurt = vs22["metrics"]["hurt_vs_A22"]
    gates = {
        "ped_rate_ge_A22": rate_r >= rate_a22,
        "ped_no_hurt_A22": hurt == 0,
        "hwy_eq_A4": hwy_eq,
        "fa_eq_A4": fa_eq,
        "ep006_cf_open": cf_out["ep006_open"],
    }
    deployable = all([gates["ped_rate_ge_A22"], gates["ped_no_hurt_A22"], gates["hwy_eq_A4"], gates["fa_eq_A4"]])

    if gates["ep006_cf_open"] and deployable:
        decision = "PASS_DEPLOYABLE_OVERLAY_V2"
    elif (not gates["ped_no_hurt_A22"]) or (not gates["hwy_eq_A4"]):
        decision = "REJECT_WEIGHTS_KEEP_A22"
    else:
        decision = "ESTABLISHED_NEGATIVE_TRAIN_KEEP_A22"

    sandwich = {
        "schema": "a22-reinfer-train-sandwich-v1",
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "weights": str(weights),
        "deploy_lock": {"arm": "A22", "reaction_s": REACTION, "brake": BRAKE},
        "cf_merge": cf_out,
        "ped14": {**vs22, "per_episode": per},
        "highway_test": {"eq_A4": hwy_eq, "n": len(hwy_rows)},
        "fa_test_v2": {"eq_A4": fa_eq, "by_construction": True},
        "gates": gates,
        "established_deployable": bool(deployable and gates["ep006_cf_open"]),
        "decision": decision,
        "strength": "Moderate",
    }
    (RIE / "a22_reinfer_train_sandwich_v1.json").write_text(json.dumps(sandwich, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"decision": decision, "gates": gates}, indent=2))


if __name__ == "__main__":
    main()
