"""Write SYNTHETIC example submissions that pass the gate (for tests and as a format reference).

Usage: python gates/make_fixtures.py --out gates/fixtures/example_pass
All numbers are fake placeholders: they demonstrate the layout and the semantics only, never real results.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (BDD_CLASSES, DET_MODELS, PROTOCOL, SEG_CLASSES, SEG_MODELS, ULTRALYTICS_PIN, class_mapping, det_pack_sha, insseg_pack_sha, load_json, vt_pack_sha, VT_MODELS, VT_PROTOCOL, vt_head,  # noqa: E402
                    sha256)

FAKE = "SYNTHETIC_FIXTURE_NOT_A_RESULT"
H64 = "ab" * 32
GPU_FINAL = "NVIDIA GeForce RTX 4060 Laptop GPU"


def _w(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # newline="\n": identical bytes (and sha256) on Windows and Linux
    if isinstance(obj, list):
        path.write_text("".join(json.dumps(o) + "\n" for o in obj), encoding="utf-8", newline="\n")
    elif isinstance(obj, str):
        path.write_text(obj, encoding="utf-8", newline="\n")
    else:
        path.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8", newline="\n")


def _env(sub: Path) -> None:
    ok = {"status": "PASS", "detail": FAKE}
    _w(sub / "env" / "gate_env.json", {"schema": "handoff-gate-env-v1", "status": "PASS",
       "checks": {k: ok for k in ("python_3_11", "torch_cu128_cuda", "ultralytics_8_4_171", "onnxruntime_cuda_ep_real", "gpu_memory_8gb")},
       "info": {"gpu_name": GPU_FINAL, "final_runtime_machine": True, "note": FAKE}})


def manifest(sub: Path, role: str) -> None:
    files = {p.relative_to(sub).as_posix(): sha256(p) for p in sorted(sub.rglob("*")) if p.is_file() and p.name != "manifest.json"}
    _w(sub / "manifest.json", {"schema": "handoff-submission-v1", "role": role, "run_id": f"fixture_{role}", "created_utc": "2026-10-02T00:00:00Z",
                               "author": FAKE, "git_revision": "0000000", "files": files})


def _track_rows(model_id: str, task: str, frames: int = 8) -> list[dict]:
    mapping = class_mapping()
    W, H = 1280, 720
    rows = []
    for i in range(frames):
        dets = []
        for tid, label, box in (("1", "car", [600 - 5 * i, 380, 760 - 5 * i, 470]), ("2", "pedestrian", [200, 300, 240, 420]),
                                (None, "traffic sign", [900, 100, 940, 140])):
            x1, y1, x2, y2 = box
            mask = None
            if task == "segment" and mapping[label] is not None:
                mask = {"format": "polygon_px", "polygons": [[[x1 + 2, y1 + 2], [x2 - 2, y1 + 2], [x2 - 2, y2 - 2], [x1 + 2, y2 - 2]]]}
            dets.append({"track_id": tid, "class_id": BDD_CLASSES.index(label), "label": label, "broad_class": mapping[label],
                         "confidence": 0.8, "bbox_xyxy_px": box, "contact_point_px": [(x1 + x2) / 2, y2], "truncated": False,
                         "mask": mask, "mask_source": "seg_model" if mask else "none"})
            if label == "car":  # optional VTC-01 field (2nd-stage body type)
                dets[-1]["vehicle_type"] = {"label": "tall", "confidence": 0.9, "model_id": "yolo11s-cls-car"} if i % 2 == 0 else None
        rows.append({"schema": "track-frame-v1", "frame_id": f"seq0001_{i:06d}", "timestamp_ns": 1_000_000_000 + i * 33_333_333,
                     "image_wh": [W, H], "source": {"sequence_id": "seq0001", "frame_index": i},
                     "model": {"model_id": model_id, "task": task, "weights_sha256": H64, "tracker": "bytetrack",
                               "tracker_config_sha256": H64},
                     "detections": dets, "timing_ms": {"preprocess": 0.5, "inference": 6.0, "postprocess": 0.8, "tracking": 0.4}})
    return rows


def _range_rows(frames: int = 8) -> list[dict]:
    rows = []
    for i in range(frames):
        cue = lambda v, s: {"value_m": v, "sigma_m": s, "reason_codes": []}  # noqa: E731
        d = 20.0 - 0.3 * i
        rows.append({"schema": "track-range-risk-v1", "frame_id": f"seq0001_{i:06d}", "timestamp_ns": 1_000_000_000 + i * 33_333_333,
                     "track_id": "1", "broad_class": "car", "depth_age_ms": 40.0,
                     "cues": {"mask_median": cue(d, 1.0), "box_core_median": cue(d + 0.4, 1.2), "box_full_median": cue(d + 1.5, 2.0),
                              "size": cue(d - 0.5, 2.5), "ground_contact": cue(d + 0.2, 1.5)},
                     "fused": {"range_longitudinal_m": d, "range_sigma_m": 0.7, "range_lateral_m": 0.3,
                               "valid_cues": ["mask_median", "box_core_median", "size", "ground_contact"], "stale": False, "reason_codes": []},
                     "temporal": {"range_m": d, "range_rate_mps": -9.0 if i else None, "sigma_m": 0.6},
                     "ttc": {"ttc_seconds": d / 9.0 if i else None, "relative_speed_mps": 9.0 if i else None,
                             "method": "linear_regression", "history_len": i + 1, "reason": "ok" if i else "insufficient_history"},
                     "lane_relation": {"relation": "SAME_LANE", "lane_model_id": "clrnet-r18", "lane_age_ms": 20.0, "reason_codes": []},
                     "risk": {"level": "caution" if i else "safe", "in_ego_path": True, "presentation": "OFF", "reason_codes": []}})
    return rows


def write_triet(sub: Path) -> None:
    proto = sha256(PROTOCOL)
    env = {"python": "3.11.9", "torch": "2.11.0+cu128", "ultralytics": ULTRALYTICS_PIN, "cuda_available": True, "gpu": GPU_FINAL}
    for m in DET_MODELS:
        _w(sub / "detection" / f"result_{m}_seed17.json", {
            "schema": "object-rv2-result-v1", "model": m, "run_name": f"{m}_seed17", "smoke": False, "environment": env,
            "protocol_sha256": proto, "overrides": {}, "params_fused": 7_000_000, "gflops_fused": 21.0, "note": FAKE,
            "dataset_pack_sha256": det_pack_sha() if len(det_pack_sha()) == 64 else H64,
            "metrics_val": {"mAP50": 0.5, "mAP50_95": 0.3, "precision": 0.6, "recall": 0.5,
                            "per_class_mAP50_95": {c: 0.3 for c in BDD_CLASSES}},
            "best_pt": {"path": "external", "bytes": 1, "sha256": H64}})
    ap = {"mAP50": 0.5, "mAP50_95": 0.3, "precision": 0.6, "recall": 0.5}
    for m in SEG_MODELS:
        _w(sub / "segmentation" / f"result_{m}_seed17.json", {
            "schema": "handoff-seg-result-v1", "model": m, "run_name": f"{m}_seed17", "smoke": False, "created_utc": "2026-10-02T00:00:00Z",
            "environment": env, "protocol_sha256": proto, "dataset_pack_sha256": insseg_pack_sha()
            if len(insseg_pack_sha()) == 64 else H64,
            "overrides": {}, "metrics_val": {"box": ap, "mask": ap, "per_class_mask_mAP50_95": {c: 0.3 for c in SEG_CLASSES}},
            "best_pt": {"path": "external", "bytes": 1, "sha256": H64}, "params_fused": 10_000_000, "gflops_fused": 40.0, "note": FAKE})
    for m in VT_MODELS:
        head = vt_head(m)
        cls_ = head["classes"]
        _w(sub / "vehicle_type" / f"result_{m}_seed17.json", {
            "schema": "vehicle-type-result-v2", "model": m, "head": [k for k, h in load_json(VT_PROTOCOL)["heads"].items() if h["run_name"] == m][0],
            "run_name": f"{m}_seed17", "smoke": False, "environment": env, "protocol_sha256": sha256(VT_PROTOCOL),
            "dataset_pack_sha256": vt_pack_sha(m) if len(vt_pack_sha(m)) == 64 else H64, "overrides": {}, "classes": cls_,
            "metrics_val": {"top1": 0.8, "top5": 1.0, "per_class_accuracy": {c: 0.8 for c in cls_}, "per_class_n": {c: 10 for c in cls_},
                            "confusion_matrix": [[8 if i == j else 0 for j in cls_] for i in cls_]},
            "best_pt": {"path": "external", "bytes": 1, "sha256": H64}, "note": FAKE})
    _w(sub / "tracking" / "bytetrack.yaml", f"# {FAKE}\ntracker_type: bytetrack\n")
    _w(sub / "tracking" / "tracking_metrics.json", {
        "schema": "handoff-tracking-v1", "dataset": "KITTI Tracking", "split": "train_eval", "sequences": ["0000"],
        "detector_model_id": "yolo11s-seg", "detector_weights_sha256": H64, "tracker": "bytetrack",
        "tracker_config_sha256": sha256(sub / "tracking" / "bytetrack.yaml"), "evaluator": {"name": FAKE, "version_or_commit": "0"},
        "metrics": {"IDF1": 0.7, "ID_switches": 10, "MOTA": 0.6, "HOTA": None}, "per_sequence": {}})
    _w(sub / "tracks" / "yolov10s" / "track_frames.jsonl", _track_rows("yolov10s", "detect"))
    _w(sub / "tracks" / "yolo11s-seg" / "track_frames.jsonl", _track_rows("yolo11s-seg", "segment"))
    stage = {"p50": 1.0, "p95": 1.5, "mean": 1.1}
    _w(sub / "latency" / "latency.json", {"schema": "object-rv2-latency-v1", "environment": {"torch": "2.11.0+cu128", "gpu": GPU_FINAL, "half": True},
       "images": 300, "rounds": 3, "models": {m: {"preprocess": stage, "inference": {"p50": 6.0, "p95": 7.0, "mean": 6.2}, "postprocess": stage,
                                                   "total": {"p50": 8.0, "p95": 10.0, "mean": 8.4}} for m in DET_MODELS + SEG_MODELS}})
    _env(sub)
    manifest(sub, "triet")


def write_khang(sub: Path) -> None:
    rows = []
    for i in range(3):
        f = sub / "depth" / "maps" / f"d{i}.npy"
        _w(f, FAKE)
        rows.append({"schema": "depth-frame-v1", "frame_id": f"seq0001_{3 * i:06d}", "timestamp_ns": 1_000_000_000 + 3 * i * 33_333_333,
                     "model": {"model_id": "depth-anything-v2-metric-outdoor-small", "weights_sha256": H64, "input_wh": [644, 364], "dtype": "float16"},
                     "depth": {"path": f"maps/d{i}.npy", "format": "npy", "width": 644, "height": 364, "sha256": sha256(f), "units": "m",
                               "scale_type": "metric", "valid_ratio": 0.97},
                     "timing_ms": {"preprocess": 1.0, "inference": 9.0, "postprocess": 0.5}})
    _w(sub / "depth" / "depth_frames.jsonl", rows)
    prior = load_json(Path(__file__).resolve().parents[1] / "contracts" / "size_prior_v1.template.json")
    prior["status"] = "filled"
    for c in list(prior["classes"].values()) + list(prior.get("vehicle_types", {}).values()):
        c.update({"length_m": 1.0, "width_m": 1.0, "height_m": 1.0, "sigma_m": 0.2, "citation": f"{FAKE} https://example.invalid"})
    _w(sub / "fusion" / "size_prior_v1.json", prior)
    _w(sub / "fusion" / "track_range_risk.jsonl", _range_rows())
    err = {"n": 100, "coverage": 0.95, "MAE_m": 1.0, "AbsRel": 0.05, "p90_abs_err_m": 2.0}
    _w(sub / "fusion" / "distance_eval.json", {"schema": "handoff-distance-eval-v1", "dataset": FAKE, "gt_source": "carla_actor_geometry",
       "frames": 10, "objects": 100, "detector_model_id": "yolo11s-seg", "depth_model_id": "depth-anything-v2-metric-outdoor-small",
       "methods": {k: err for k in ("mask_median", "box_core_median", "box_full_median", "fused")}, "per_class": {},
       "size_prior_sha256": sha256(sub / "fusion" / "size_prior_v1.json"), "tuned_on_this_set": False})
    _env(sub)
    manifest(sub, "khang")


def write_integration(sub: Path) -> None:
    st = {"p50": 15.0, "p95": 30.0, "mean": 17.0, "n": 200}
    _w(sub / "parallel" / "parallel_D.json", {"schema": "object-rv2-parallel-v3", "dummy": False,
       "models": ["lane_clrnet_onnx", "object_yolo11s-seg", "depth_da2_small"],
       "backend_info": {"lane_clrnet_onnx": {"onnx_providers_active": ["CUDAExecutionProvider", "CPUExecutionProvider"]}},
       "stale_ms": 300.0, "source_fps": 30.0, "every": {"depth_da2_small": 3}, "max_inflight": 2, "gpu_peak_allocated_mb_torch": 900.0,
       "runs": {"parallel": {"frames": 200, "wall_s": 6.6, "throughput_fps": 30.0, "e2e_ms_from_capture": st, "per_model_infer_ms": {},
                             "per_model_age_ms": {}, "degraded_frames": 0, "reason_counts": {}, "dropped_frames": 0, "offered_frames": 200}},
       "note": FAKE})
    _w(sub / "parallel" / "track_frames.jsonl", _track_rows("yolo11s-seg", "segment"))
    _w(sub / "parallel" / "track_range_risk.jsonl", _range_rows())
    _env(sub)
    manifest(sub, "integration")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    write_triet(a.out / "triet")
    write_khang(a.out / "khang")
    write_integration(a.out / "integration")
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
