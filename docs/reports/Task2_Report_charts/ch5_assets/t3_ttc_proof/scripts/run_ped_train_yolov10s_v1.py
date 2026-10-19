# -*- coding: utf-8 -*-
"""P1: Fine-tune yolov10s seed=17 on BDD det v2 for H3 size-TTC attack."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(r"D:\wt_ttc_proof")
RIE = ROOT / "docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2"
WORK = Path(r"D:\adas_rtx4060\ttc_proof\work\ped_train_v1")
BASE = Path(r"D:\adas_rtx4060\yolov10s_det\yolov10s_best.pt")
DATA = Path(r"D:\adas_rtx4060\ttc_proof\work\ped_train_v1\bdd_person_subset_v1\data.yaml")
SEED = 17
IMGSZ = 960
EPOCHS = 100
PATIENCE = 40


def file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def train_with_batch(batch: int, resume: bool, time_hours: float | None) -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(BASE))
    kwargs = dict(
        data=str(DATA),
        imgsz=IMGSZ,
        epochs=EPOCHS,
        batch=batch,
        seed=SEED,
        patience=PATIENCE,
        project=str(WORK / "runs"),
        name="yolov10s_pedfinetune_seed17",
        exist_ok=True,
        resume=resume,
        device=0,
        workers=0,
        save=True,
        plots=False,
        verbose=True,
    )
    if time_hours is not None and time_hours > 0:
        kwargs["time"] = float(time_hours)
    model.train(**kwargs)


def main() -> int:
    assert BASE.exists(), BASE
    assert DATA.exists(), DATA
    train_img = Path(r"D:\adas_rtx4060\ttc_proof\work\ped_train_v1\bdd_person_subset_v1\images\train")
    n_train = len(list(train_img.glob("*.jpg"))) if train_img.exists() else 0
    if n_train < 1000:
        print(json.dumps({"success": False, "error": f"train images too few: {n_train}"}))
        return 1

    deadline = os.environ.get("AFK10H_DEADLINE_UNIX")
    deadline_ts = float(deadline) if deadline else None
    time_hours = None
    if deadline_ts:
        time_hours = max(0.1, (deadline_ts - time.time()) / 3600.0)

    run_dir = WORK / "runs" / "yolov10s_pedfinetune_seed17"
    last_pt = run_dir / "weights" / "last.pt"
    best_pt = run_dir / "weights" / "best.pt"
    resume = last_pt.exists()

    cfg = {
        "schema": "ped-train-yolov10s-v1",
        "utc_start": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hypothesis": (
            "Fine-tune yolov10s seed=17 improves distant ped boxes so A22 size-prior "
            "TTC enters [2.2,5.0) early enough for CF@1.2 on ep006_PED"
        ),
        "base_ckpt": str(BASE),
        "base_sha256": file_sha256(BASE),
        "data_yaml": str(DATA),
        "n_train_images": n_train,
        "seed": SEED,
        "imgsz": IMGSZ,
        "epochs": EPOCHS,
        "patience": PATIENCE,
        "holdout_leak_ban": [
            "ep006_PED_ClearNoon_30kmh_0011",
            "ep014_PED_ClearNoon_50kmh_0011",
            "ep015_PED_ClearNight_50kmh_0011",
        ],
        "train_source": "BDD100K det yolo v2 only (no crash holdout frames)",
        "resume": resume,
        "time_hours_budget": time_hours,
        "batch_tried": [],
        "oom_overrides": [],
    }

    # clear stale label caches (Windows file-lock WinError 32)
    for cache in Path(r'D:\adas_rtx4060\int01w\datasets\bdd100k_det_yolo\labels').glob('*.cache*'):
        try:
            cache.unlink()
        except Exception as e:
            print('cache unlink', cache, e, flush=True)
            time.sleep(2)
            try:
                cache.unlink()
            except Exception:
                pass

    err = None
    for b in (4, 2, 1):
        if deadline_ts and time.time() > deadline_ts:
            err = "deadline_before_train_start"
            break
        if deadline_ts:
            time_hours = max(0.05, (deadline_ts - time.time()) / 3600.0)
        cfg["batch_tried"].append(b)
        try:
            print(f"TRAIN start batch={b} resume={resume} time_h={time_hours} n_train={n_train}", flush=True)
            train_with_batch(b, resume=resume, time_hours=time_hours)
            cfg["batch_final"] = b
            err = None
            break
        except Exception as e:
            msg = str(e).lower()
            err = traceback.format_exc()
            print("TRAIN fail batch", b, e, flush=True)
            if ("out of memory" in msg) or ("cuda" in msg and "memory" in msg):
                cfg["oom_overrides"].append({"batch": b, "error": str(e)[:300]})
                resume = last_pt.exists()
                continue
            if "not enough memory" in msg or "defaultcpuallocator" in msg:
                print("CPU RAM OOM; retry lower batch", flush=True)
                time.sleep(3)
                continue
            if "winerror 32" in msg or "being used by another process" in msg:
                print("cache lock; sleep and retry same batch", flush=True)
                time.sleep(5)
                for cache in Path(r'D:\adas_rtx4060\int01w\datasets\bdd100k_det_yolo\labels').glob('*.cache*'):
                    try:
                        cache.unlink()
                    except Exception:
                        pass
                continue
            # non-retryable
            break

    cfg["utc_end"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    cfg["best_pt"] = str(best_pt) if best_pt.exists() else None
    cfg["last_pt"] = str(last_pt) if last_pt.exists() else None
    cfg["success"] = bool((best_pt.exists() or last_pt.exists()) and err is None)
    if err and not cfg["success"]:
        cfg["error"] = err[-2000:] if isinstance(err, str) else str(err)
    cfg["deploy_candidate_pt"] = cfg["best_pt"] or cfg["last_pt"]
    if cfg["deploy_candidate_pt"] and Path(cfg["deploy_candidate_pt"]).exists():
        cfg["deploy_candidate_sha256"] = file_sha256(Path(cfg["deploy_candidate_pt"]))

    result = {**cfg, "model": "yolov10s_pedfinetune", "seed": SEED}
    WORK.mkdir(parents=True, exist_ok=True)
    RIE.mkdir(parents=True, exist_ok=True)
    (WORK / "result_yolov10s_pedfinetune_seed17.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (RIE / "ped_train_v1.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"success": result["success"], "pt": result.get("deploy_candidate_pt"), "batch": result.get("batch_final")}, indent=2))
    return 0 if result["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
