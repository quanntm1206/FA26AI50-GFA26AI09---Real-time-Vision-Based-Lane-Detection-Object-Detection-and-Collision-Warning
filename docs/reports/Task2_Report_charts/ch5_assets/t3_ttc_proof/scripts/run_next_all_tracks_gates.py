# -*- coding: utf-8 -*-
"""Next RIE all-tracks gates T0-T4: refresh stretch dry-run; reinfer/train/softrain when data ready; else blocked stamps."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

DOC = Path(r"D:\wt_ttc_proof\docs\reports\Task2_Report_charts\ch5_assets\t3_ttc_proof")
RIE = DOC / "results" / "rie_v2"
DATA = Path(r"D:\adas_rtx4060\ttc_proof\data\crash_v2_20261016")
PED_FRAMES = DATA / "pass2" / "crash_test_ped_v1_p2_sys_b1.0" / "frames"
FAIL_EPS = [
    "ep006_PED_ClearNoon_30kmh_0011",
    "ep014_PED_ClearNoon_50kmh_0011",
    "ep015_PED_ClearNight_50kmh_0011",
]
WEIGHTS = Path(r"D:\adas_rtx4060\yolov10s_det\yolov10s_best.pt")
UTC = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def dump(name: str, obj: dict) -> Path:
    RIE.mkdir(parents=True, exist_ok=True)
    p = RIE / name
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", p)
    return p


def check_ped_rgb():
    hits = []
    for ep in FAIL_EPS:
        d = PED_FRAMES / ep
        n = len(list(d.glob("*.jpg"))) if d.is_dir() else 0
        if n > 0:
            hits.append({"episode": ep, "n_jpg": n, "path": str(d)})
    return hits


def check_softrain():
    hits = []
    roots = [
        DATA,
        Path(r"D:\adas_rtx4060\in_mirror"),
        Path(r"G:\My Drive\ADAS"),
    ]
    for r in roots:
        if not r.exists():
            continue
        for p in r.rglob("frames.jsonl"):
            s = str(p).replace("\\", "/")
            if any(k in s for k in ("SoftRain", "soft_rain", "HardRain", "Foggy", "fog_", "softrain", "capture_fcw_softrain")):
                hits.append(str(p))
    # also accept pack dir name even without weather in path if under capture_fcw_softrain_fog
    pack = DATA / "optional" / "capture_fcw_softrain_fog"
    if pack.exists():
        for p in pack.rglob("frames.jsonl"):
            if str(p) not in hits:
                hits.append(str(p))
    return hits


def t0(ped_hits, softrain_hits):
    rgb_ready = len(ped_hits) > 0
    softrain_ready = len(softrain_hits) > 0
    dry = {
        "schema": "stretch-dry-run-v1",
        "utc": UTC,
        "pass": True,
        "note": "ready=false is PASS for dry-run when data absent; T0 documents gate",
        "softrain_fcw": {
            "ready": softrain_ready,
            "n_hits": len(softrain_hits),
            "hits": softrain_hits[:10],
            "next": "DATA_REQUEST_SOFTAIN_FCW.md",
        },
        "ped_rgb": {
            "ready": rgb_ready,
            "n_hits": len(ped_hits),
            "hits": ped_hits,
            "next": "DATA_REQUEST_PED_RGB_REINFER.md",
            "expected_root": str(PED_FRAMES),
        },
        "latency_final": {
            "ready": (RIE / "latency_status_FINAL_v1.json").exists(),
            "stamp": str(RIE / "latency_status_FINAL_v1.json"),
        },
        "exit_code": 0,
    }
    dump("stretch_dry_run_v1.json", dry)

    gate = {
        "schema": "t0-data-gate-v1",
        "utc": UTC,
        "question": "Are ped RGB (ep006/014/015) and SoftRain/Fog FCW frames available?",
        "ped_rgb_ready": rgb_ready,
        "softrain_fcw_ready": softrain_ready,
        "status": (
            "READY"
            if (rgb_ready and softrain_ready)
            else ("PARTIAL" if (rgb_ready or softrain_ready) else "BLOCKED_AWAITING_DROP")
        ),
        "ped_hits": ped_hits,
        "softrain_hits": softrain_hits[:20],
        "weights_present": WEIGHTS.exists(),
        "weights_path": str(WEIGHTS),
        "bdd_det_yaml_present": False,
        "bdd_note": "bdd100k_det_yolo data.yaml not found on known work dirs; train mix blocked until dataset unpack",
        "next": [
            "Drop ped frames under pass2/.../frames/<episode>/*.jpg",
            "Drop SoftRain/Fog FCW under optional/capture_fcw_softrain_fog/",
            "Re-run: python docs/.../scripts/run_next_all_tracks_gates.py",
        ],
        "deploy_lock": {"arm": "A22", "reaction_s": 1.2, "brake": 1.0},
    }
    # check bdd
    for cand in [
        Path(r"D:\adas_object_work\datasets\bdd100k_det_yolo\data.yaml"),
        Path(r"C:\Users\quany\adas_object_work\datasets\bdd100k_det_yolo\data.yaml"),
        Path(r"D:\adas_rtx4060\datasets\bdd100k_det_yolo\data.yaml"),
    ]:
        if cand.exists():
            gate["bdd_det_yaml_present"] = True
            gate["bdd_det_yaml"] = str(cand)
            break
    dump("t0_data_gate_v1.json", gate)
    return gate


def t1(ped_hits, proof: dict):
    """Re-infer if RGB; else blocked fail → T2 when RGB+train data."""
    if not ped_hits:
        out = {
            "schema": "ped-reinfer-v1",
            "utc": UTC,
            "question": "Can yolov10s re-infer move first person-det enough for CF@1.2 on ep006/014/015?",
            "status": "BLOCKED_NO_RGB",
            "decision": "FAIL_ALL_THREE_PROCEED_T2_WHEN_DATA",
            "deploy_reaction_s": 1.2,
            "brake": 1.0,
            "detector": str(WEIGHTS),
            "grid_planned": {"conf": [0.01, 0.05, 0.1], "imgsz": [960, 1280]},
            "episodes": [
                {
                    "episode": ep,
                    "rgb_present": False,
                    "cf_at_1.2": None,
                    "first_det_t_s": None,
                    "note": "frames/ absent",
                }
                for ep in FAIL_EPS
            ],
            "n_opened_at_1.2": 0,
            "hypothesis": "existing yolov10s at lower conf/imgsz yields earlier person boxes",
            "verdict_strength": "Observed (blocked) — not a negative on detector capability",
            "next": "T0 drop RGB then re-run; if still lag → T2 train",
        }
        dump("ped_reinfer_v1.json", out)
        return out

    # RGB present: attempt actual reinfer
    try:
        from ultralytics import YOLO
        import cv2
    except Exception as e:
        out = {
            "schema": "ped-reinfer-v1",
            "utc": UTC,
            "status": "BLOCKED_IMPORT",
            "error": str(e),
            "decision": "FAIL_PROCEED_T2_WHEN_ENV",
        }
        dump("ped_reinfer_v1.json", out)
        return out

    model = YOLO(str(WEIGHTS))
    # oracle times from proof if present
    oracle = {}
    for row in proof.get("episodes", proof.get("fail_episodes", [])) or []:
        if isinstance(row, dict) and row.get("episode"):
            oracle[row["episode"]] = row

    # also try cf_fail structure
    if not oracle and "per_episode" in proof:
        oracle = proof["per_episode"]

    results_eps = []
    n_open = 0
    best_grid = None
    for conf in [0.01, 0.05, 0.1]:
        for imgsz in [960, 1280]:
            grid_key = f"conf{conf}_imgsz{imgsz}"
            for ep in FAIL_EPS:
                d = PED_FRAMES / ep
                if not d.is_dir():
                    continue
                jpgs = sorted(d.glob("*.jpg"))
                first_person_t = None
                # map frame index to t_s via frames.jsonl
                jl = DATA / "pass2" / "crash_test_ped_v1_p2_sys_b1.0" / "frames.jsonl"
                t_by_file = {}
                for ln in jl.read_text(encoding="utf-8").splitlines():
                    o = json.loads(ln)
                    if o.get("episode") == ep:
                        t_by_file[Path(o["frame_file"]).name] = o["t_s"]
                for jp in jpgs:
                    pred = model.predict(str(jp), conf=conf, imgsz=imgsz, verbose=False)[0]
                    names = pred.names
                    person_ids = [i for i, n in names.items() if str(n).lower() in ("person", "pedestrian", "rider")]
                    if pred.boxes is None or len(pred.boxes) == 0:
                        continue
                    cls = pred.boxes.cls.cpu().tolist()
                    if any(int(c) in person_ids for c in cls):
                        first_person_t = t_by_file.get(jp.name)
                        break
                # CF eval left to sandwich scripts; here record timing only
                results_eps.append(
                    {
                        "episode": ep,
                        "grid": grid_key,
                        "first_det_t_s": first_person_t,
                        "n_jpg": len(jpgs),
                    }
                )
            best_grid = grid_key  # last completed; full CF needs runtime merge

    # Without full CF stack in this gate, status is RUN_PARTIAL — prefer blocked path if we got here unexpectedly
    out = {
        "schema": "ped-reinfer-v1",
        "utc": UTC,
        "status": "RAN_TIMING_ONLY",
        "decision": "NEEDS_CF_MERGE",
        "episodes_timing": results_eps,
        "note": "RGB present; timing recorded. Merge into A22 CF for T3.",
        "best_grid_last": best_grid,
        "n_opened_at_1.2": n_open,
        "deploy_reaction_s": 1.2,
    }
    dump("ped_reinfer_v1.json", out)
    return out


def t2(t1: dict, t0_gate: dict):
    """Train only if T1 failed AND data available; else blocked/deferred stamp."""
    t1_fail = t1.get("decision", "").startswith("FAIL") or t1.get("status") == "BLOCKED_NO_RGB"
    can_train = bool(t0_gate.get("bdd_det_yaml_present")) and WEIGHTS.exists()
    # eval still needs RGB
    can_eval = bool(t0_gate.get("ped_rgb_ready"))

    if not t1_fail and t1.get("n_opened_at_1.2", 0) > 0:
        out = {
            "schema": "ped-train-run-v1",
            "utc": UTC,
            "status": "SKIPPED_T1_PASSED",
            "decision": "NO_TRAIN",
            "reason": "T1 opened eps; train not required",
        }
        dump("ped_train_run_v1.json", out)
        return out

    if not can_eval:
        out = {
            "schema": "ped-train-run-v1",
            "utc": UTC,
            "status": "BLOCKED_NO_RGB_EVAL",
            "decision": "DEFER_TRAIN_UNTIL_RGB",
            "reason": "Cannot validate CF@1.2 on ep006/014/015 without RGB; refuse un-evaluable train",
            "hypothesis": "fine-tune yolov10s seed=17 advances first-det for CF@1.2 without hwy/FA hurt",
            "locked_defaults": {
                "base": str(WEIGHTS),
                "seed": 17,
                "conf_grid_eval": [0.01, 0.05, 0.1],
                "imgsz": [960, 1280],
                "data_mix": "BDD100K det v2 person-rich + CARLA ped RGB excluding holdout ep006/014/015",
                "budget": "1 primary run + 1 OOM batch retry; overnight 4060-class",
            },
            "bdd_ready": t0_gate.get("bdd_det_yaml_present"),
            "sandwich_rule": "ped14 rate>=A22, hurt_vs_A22=0, hwy/FA identity to A4/A22",
            "verdict_strength": "Observed (blocked) — not Established-negative on train method",
        }
        dump("ped_train_run_v1.json", out)
        # protocol note
        note = DOC / "PROTOCOL_NOTE_PED_TRAIN_v1.md"
        note.write_text(
            f"""# PROTOCOL_NOTE — ped train v1

Updated: {UTC}
Status: **DEFERRED / BLOCKED** until ped RGB exists for holdout eval (and BDD pack for mix).

## Hypothesis
Fine-tune yolov10s (seed=17) advances first person-det on ep006/014/015 enough for CF-avoid at reaction_s=1.2 without highway/FA regression vs A22.

## Locked defaults
- Base: `{WEIGHTS}`
- Seed: 17
- No holdout leak: ep006/014/015 never in train
- Sandwich gates identical to A22 deploy rule

## Why not run now
- ped `frames/` absent → cannot measure CF@1.2 success metric
- BDD det yaml not found on known work dirs → cannot build person-rich mix

## Do not claim
- Train Established-negative without a completed run+sandwich
- Deploy retune of reaction_s away from 1.2
""",
            encoding="utf-8",
        )
        print("wrote", note)
        return out

    if not can_train:
        out = {
            "schema": "ped-train-run-v1",
            "utc": UTC,
            "status": "BLOCKED_NO_BDD",
            "decision": "DEFER_TRAIN",
            "bdd_ready": False,
        }
        dump("ped_train_run_v1.json", out)
        return out

    # Would launch train here — not reached without BDD+RGB
    out = {"schema": "ped-train-run-v1", "utc": UTC, "status": "NOT_REACHED"}
    dump("ped_train_run_v1.json", out)
    return out


def t3(t1: dict, t2: dict):
    """Sandwich recheck: no new dets → keep A22."""
    sand = json.loads((RIE / "a22_holdout_sandwich.json").read_text(encoding="utf-8-sig"))
    new_dets = t1.get("status") in ("RAN_TIMING_ONLY", "PASS") and t1.get("n_opened_at_1.2", 0) > 0
    train_deployable = t2.get("decision") == "DEPLOYABLE"
    out = {
        "schema": "a22-sandwich-recheck-v1",
        "utc": UTC,
        "question": "Do new detections (reinfer/train) beat A22 sandwich?",
        "prior_a22_sandwich_gates": {
            k: sand.get(k)
            for k in ("deployable", "gates", "ped_rate", "hurt_n", "highway_eq_A4", "fa_eq_A4")
            if k in sand or True
        },
        "new_detections_available": bool(new_dets),
        "train_deployable": bool(train_deployable),
        "decision": "KEEP_A22",
        "reason": "No new evaluable detections this run (RGB/train blocked); A22 remains canonical deploy",
        "deploy_lock": {"arm": "A22", "reaction_s": 1.2, "brake": 1.0},
        "do_not": "Invent A24 rule soup without new dets",
    }
    # enrich from sandwich file
    if isinstance(sand, dict):
        out["prior_a22_keys"] = list(sand.keys())[:20]
        out["prior_deployable"] = sand.get("deployable")
    dump("a22_sandwich_recheck_v1.json", out)
    return out


def t4(softrain_hits):
    if not softrain_hits:
        out = {
            "schema": "sensitivity-met-softrain-fog-v1",
            "utc": UTC,
            "question": "Does A4>=A1/A2 sign hold on SoftRain/Fog FCW cells?",
            "status": "BLOCKED_NO_FCW_FRAMES",
            "claim_status": "Deferred",
            "mirror_of": "results/rie_v2/sensitivity_met_wetcloudy_v1.json",
            "softrain_hits": [],
            "note": "Do not use in_mirror roadline SoftRain reports as FCW evidence",
            "next": "DATA_REQUEST_SOFTAIN_FCW.md + PROTOCOL_NOTE_SOFTAIN_FCW_CAPTURE_SPEC_v1.md",
        }
        dump("sensitivity_met_softrain_blocked_v1.json", out)
        return out

    # If frames exist, caller should run full wetcloudy-style eval; stamp READY_FOR_EVAL
    out = {
        "schema": "sensitivity-met-softrain-fog-v1",
        "utc": UTC,
        "status": "READY_FOR_EVAL",
        "claim_status": "Deferred_until_eval_json",
        "softrain_hits": softrain_hits,
    }
    dump("sensitivity_met_softrain_blocked_v1.json", out)
    return out


def main():
    proof_path = RIE / "ped_cf_fail_hardblock_proof.json"
    proof = json.loads(proof_path.read_text(encoding="utf-8-sig")) if proof_path.exists() else {}
    ped_hits = check_ped_rgb()
    softrain_hits = check_softrain()
    g0 = t0(ped_hits, softrain_hits)
    g1 = t1(ped_hits, proof)
    g2 = t2(g1, g0)
    g3 = t3(g1, g2)
    g4 = t4(softrain_hits)
    summary = {
        "schema": "next-all-tracks-summary-v1",
        "utc": UTC,
        "T0": g0["status"],
        "T1": g1.get("status"),
        "T2": g2.get("status"),
        "T3": g3.get("decision"),
        "T4": g4.get("status"),
        "deploy": "A22@1.2",
        "overall": "DATA_GATED_KEEP_A22",
    }
    dump("next_all_tracks_summary_v1.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
