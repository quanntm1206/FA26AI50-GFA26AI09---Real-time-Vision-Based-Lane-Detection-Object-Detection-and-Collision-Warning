# -*- coding: utf-8 -*-
"""N1: Overlay yolov10s reinfer peds into runtime track_frames; A22 CF@1.2 on fail eps."""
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
from ttc_proof.rules import first_warning, _inject_size_prior_person_risk, jl, find_stem  # noqa: E402

RIE = ROOT / "docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2"
PED_FRAMES = Path(
    r"D:\adas_rtx4060\ttc_proof\data\crash_v2_20261016\pass2\crash_test_ped_v1_p2_sys_b1.0\frames"
)
GT_JL = Path(
    r"D:\adas_rtx4060\ttc_proof\data\crash_v2_20261016\pass2\crash_test_ped_v1_p2_sys_b1.0\frames.jsonl"
)
RUNTIME = Path(r"D:\adas_rtx4060\ttc_proof\data\crash_v2_20261016\runtime\test_ped")
WEIGHTS = Path(r"D:\adas_rtx4060\yolov10s_det\yolov10s_best.pt")
WORK = Path(r"D:\adas_rtx4060\ttc_proof\work\reinfer_cf_merge_v1")
FAIL_EPS = [
    "ep006_PED_ClearNoon_30kmh_0011",
    "ep014_PED_ClearNoon_50kmh_0011",
    "ep015_PED_ClearNight_50kmh_0011",
]
CONF, IMGSZ = 0.01, 960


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
    """Rewrite track_frames detections with reinfer pedestrian boxes; strip person risk so A22 injects."""
    par = run_dir / "parallel"
    tf = find_stem(par if par.exists() else run_dir, "track_frames")
    rf = find_stem(par if par.exists() else run_dir, "track_range_risk")
    assert tf and rf
    frames_dir = PED_FRAMES / ep
    jpgs = sorted(frames_dir.glob("*.jpg"))
    tracks = jl(tf)
    # map frame_index -> jpg
    by_idx = {}
    for jp in jpgs:
        # 000040.jpg -> 40
        try:
            by_idx[int(jp.stem)] = jp
        except ValueError:
            pass

    first_ped_t = None
    n_ped_frames = 0
    new_tracks = []
    for t in tracks:
        fid = t["frame_id"]
        idx = t.get("source", {}).get("frame_index")
        if idx is None:
            # parse from frame_id suffix
            try:
                idx = int(fid.rsplit("_", 1)[-1])
            except Exception:
                idx = None
        dets = list(t.get("detections") or [])
        # drop old pedestrian/person
        dets = [d for d in dets if str(d.get("label", "")).lower() not in ("pedestrian", "person", "rider")]
        jp = by_idx.get(idx) if idx is not None else None
        if jp is not None and jp.exists():
            pred = model.predict(str(jp), conf=CONF, imgsz=IMGSZ, verbose=False)[0]
            names = pred.names
            ped_ids = {i for i, n in names.items() if str(n).lower() in ("person", "pedestrian", "rider")}
            if pred.boxes is not None and len(pred.boxes):
                xyxy = pred.boxes.xyxy.cpu().tolist()
                cls = pred.boxes.cls.cpu().tolist()
                confs = pred.boxes.conf.cpu().tolist()
                tid = 9000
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
                    # t_s from gt later
        t2 = dict(t)
        t2["detections"] = dets
        t2["model"] = dict(t.get("model") or {})
        t2["model"]["model_id"] = "yolov10s_reinfer_overlay"
        new_tracks.append(t2)

    # write track_frames
    with tf.open("w", encoding="utf-8") as f:
        for t in new_tracks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    # strip person risk rows so A22 size-prior inject fires from new track_frames
    risk_rows = jl(rf)
    kept = [r for r in risk_rows if str(r.get("broad_class", "")).lower() not in ("person", "pedestrian")]
    with rf.open("w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {"n_ped_frames": n_ped_frames, "n_tracks": len(new_tracks)}


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(WEIGHTS))
    curve = load_a_curve()
    results = []
    n_open = 0
    for ep in FAIL_EPS:
        src = find_run_dir(ep)
        dst = WORK / src.name
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        meta = overlay_track_frames(dst, ep, model)
        gt = load_gt(ep)
        # map first reinfer ped frame time
        first_reinfer_t = None
        tf = find_stem(dst / "parallel", "track_frames") or find_stem(dst, "track_frames")
        for t in jl(tf):
            if any(str(d.get("label", "")).lower() in ("pedestrian", "person", "rider") for d in (t.get("detections") or [])):
                # find t_s
                fid = t["frame_id"]
                g = next((r for r in gt if r["frame_id"] == fid), None)
                if g:
                    first_reinfer_t = float(g["t_s"])
                    break

        t_warn = first_warning("A22", gt, dst, debounce=2, warm_s=2.0)
        oc = predict_outcome(gt, t_warn, reaction_s=1.2, brake=1.0, a_curve=curve)
        # also CF if warn at max(first_reinfer, warm_s)
        raw_warn = None
        if first_reinfer_t is not None:
            raw_warn = max(2.0, first_reinfer_t)
        oc_raw = predict_outcome(gt, raw_warn, reaction_s=1.2, brake=1.0, a_curve=curve) if raw_warn is not None else None

        avoided = bool(oc.get("avoided"))
        if avoided:
            n_open += 1
        row = {
            "episode": ep,
            "run_dir": str(dst),
            "overlay": meta,
            "first_reinfer_ped_t_s": first_reinfer_t,
            "A22_t_warn_s": t_warn,
            "cf_at_1.2": {
                "avoided": avoided,
                "outcome": oc.get("outcome"),
                "pred_collision": oc.get("pred_collision"),
                "pred_min_gap_m": oc.get("pred_min_gap_m"),
            },
            "cf_at_raw_reinfer_warn": None
            if oc_raw is None
            else {
                "t_warn_s": raw_warn,
                "avoided": bool(oc_raw.get("avoided")),
                "outcome": oc_raw.get("outcome"),
            },
            "corpus": "regen_rgb_overlay_on_sealed_runtime_gt",
        }
        results.append(row)
        print(ep, "first_reinfer", first_reinfer_t, "A22_warn", t_warn, "avoided", avoided, flush=True)

    out = {
        "schema": "ped-reinfer-cf-merge-v1",
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "question": "Do reinfer overlays open CF@1.2 under A22 for ep006/014/015?",
        "deploy_lock": {"arm": "A22", "reaction_s": 1.2, "brake": 1.0},
        "grid": {"conf": CONF, "imgsz": IMGSZ, "weights": str(WEIGHTS)},
        "n_open_at_1.2": n_open,
        "decision": "PASS_PARTIAL" if n_open > 0 else "FAIL_ALL_THREE",
        "strength": "Moderate (regen_corpus)" if n_open > 0 else "Established-negative (regen_corpus)",
        "episodes": results,
        "fidelity_note": "schema-compatible regen RGB overlaid on sealed runtime GT; not pixel-identical originals",
    }
    path = RIE / "ped_reinfer_cf_merge_v1.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"decision": out["decision"], "n_open": n_open}, indent=2))
    print("wrote", path)


if __name__ == "__main__":
    main()
