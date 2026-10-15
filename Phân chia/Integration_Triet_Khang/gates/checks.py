"""One function per requirement id. Missing evidence -> PENDING; present but wrong -> FAIL. See REQUIREMENTS.md."""
from __future__ import annotations

import statistics
from collections import defaultdict
from pathlib import Path
from typing import Callable

from common import (ASSIGNMENT, BDD_CLASSES, DET_MODELS, FAIL, MACHINE_ROLES, PASS, PENDING, SEG_CLASSES, SEG_MODELS, THRESHOLDS,
                    ULTRALYTICS_PIN, DET_PACK_KEY, Result, accepted_protocol_shas, class_mapping, det_pack_sha, final_or_provisional, insseg_pack_sha, role_vt_models, vt_head, vt_pack_sha, VT_PROTOCOL,
                    TRACKING_PROTOCOL, load_json, load_jsonl, role_models, schema, schema_errors, sha256,
                    tracking_detector_conf, tracking_detector_half, tracking_detector_imgsz, tracking_report_split, tracking_tracker_config_sha,
                    tracking_tracker_name)
from jsonschema_lite import validate
import copy

T = THRESHOLDS


# ----------------------------------------------------------------------------------------------------- common
def art_01(sub: Path, role: str) -> Result:
    p = sub / "manifest.json"
    if not p.is_file():
        return Result("ART-01", PENDING, ["manifest.json missing"])
    man = load_json(p)
    errs = schema_errors(man, "submission_manifest_v1")
    if errs:
        return Result("ART-01", FAIL, errs)
    det = []
    if man["role"] != role:
        det.append(f"manifest role '{man['role']}' != --role '{role}'")
    on_disk = {q.relative_to(sub).as_posix() for q in sub.rglob("*") if q.is_file() and q.name != "manifest.json"}
    for rel in sorted(on_disk - set(man["files"])):
        det.append(f"file not listed in manifest: {rel}")
    for rel, h in sorted(man["files"].items()):
        f = sub / rel
        if not f.is_file():
            det.append(f"listed file missing: {rel}")
        elif sha256(f) != h:
            det.append(f"sha256 mismatch: {rel}")
    notes = []
    for name, ext in man.get("external_files", {}).items():
        ep = Path(ext["path"])
        if ep.is_file():
            if sha256(ep) != ext["sha256"]:
                det.append(f"external sha256 mismatch: {name}")
        else:
            notes.append(f"external file not reachable from this machine (hash recorded only): {name}")
    return Result("ART-01", FAIL if det else PASS, det + notes)


def env_01(sub: Path, role: str) -> Result:
    p = sub / "env" / "gate_env.json"
    if not p.is_file():
        return Result("ENV-01", PENDING, ["env/gate_env.json missing (run gates/gate_env.py on the machine that produced the results)"])
    env = load_json(p)
    if env.get("schema") != "handoff-gate-env-v1":
        return Result("ENV-01", FAIL, ["env/gate_env.json has wrong schema"])
    failed = [k for k, v in env.get("checks", {}).items() if v.get("status") != PASS]
    return Result("ENV-01", FAIL if failed else PASS, [f"check failed: {k}: {env['checks'][k].get('detail')}" for k in failed])


# ----------------------------------------------------------------------------------------------------- Triết
_DET_KEYS = ("schema", "model", "run_name", "smoke", "environment", "protocol_sha256", "overrides", "metrics_val",
             "best_pt", "params_fused", "gflops_fused", "dataset_pack_sha256")


def _det_results(sub: Path, models=DET_MODELS) -> dict[str, dict]:
    out = {}
    for m in models:
        p = sub / "detection" / f"result_{m}_seed17.json"
        if p.is_file():
            out[m] = load_json(p)
    return out


def det_01(sub: Path, role: str) -> Result:
    models = role_models(role)[0]
    res = _det_results(sub, models)
    if len(res) < len(models):
        return Result("DET-01", PENDING, [f"missing detection/result_{m}_seed17.json" for m in models if m not in res])
    det, protos, pack_sha = [], accepted_protocol_shas(), det_pack_sha()
    for m, r in res.items():
        miss = [k for k in _DET_KEYS if k not in r]
        if miss:
            det.append(f"{m}: missing keys {miss}")
            continue
        if r["schema"] != "object-rv2-result-v1" or r["model"] != m or r["smoke"] is not False:
            det.append(f"{m}: schema/model/smoke wrong ({r['schema']}, {r['model']}, smoke={r['smoke']})")
        if r["protocol_sha256"] not in protos:
            det.append(f"{m}: protocol_sha256 not an accepted protocol")
        if r["environment"].get("ultralytics") != ULTRALYTICS_PIN:
            det.append(f"{m}: ultralytics {r['environment'].get('ultralytics')} != {ULTRALYTICS_PIN}")
        if set(r["overrides"]) - {"batch", "workers"}:
            det.append(f"{m}: forbidden overrides {sorted(set(r['overrides']) - {'batch', 'workers'})}")
        if pack_sha != "PENDING_PACK_BUILD" and r.get("dataset_pack_sha256") != pack_sha:
            det.append(f"{m}: dataset_pack_sha256 {r.get('dataset_pack_sha256')} != registered {DET_PACK_KEY} {pack_sha}")
    if det:
        return Result("DET-01", FAIL, det)
    if pack_sha == "PENDING_PACK_BUILD":
        return Result("DET-01", PENDING, [f"results valid but the {DET_PACK_KEY} sha is not registered in protocol/dataset_registry_v1.json yet"])
    return Result("DET-01", PASS, [])


def det_02(sub: Path, role: str) -> Result:
    models = role_models(role)[0]
    res = _det_results(sub, models)
    if len(res) < len(models):
        return Result("DET-02", PENDING, ["needs all detection results (DET-01)"])
    det, info = [], []
    for m, r in res.items():
        mv = r.get("metrics_val", {})
        for k in ("mAP50", "mAP50_95", "precision", "recall"):
            v = mv.get(k)
            if not isinstance(v, (int, float)) or not 0 <= v <= 1:
                det.append(f"{m}: metrics_val.{k} invalid ({v})")
        pc = mv.get("per_class_mAP50_95", {})
        if set(pc) != set(BDD_CLASSES):
            det.append(f"{m}: per_class_mAP50_95 classes {sorted(pc)} != 10 BDD classes")
        bp = r.get("best_pt", {})
        if len(str(bp.get("sha256", ""))) != 64:
            det.append(f"{m}: best_pt.sha256 missing")
        info.append(f"{m}: mAP50-95 {mv.get('mAP50_95')}, params_fused {r.get('params_fused')}")
    return Result("DET-02", FAIL if det else PASS, det + info)


def _seg_results(sub: Path, models=SEG_MODELS) -> dict[str, dict]:
    out = {}
    for m in models:
        p = sub / "segmentation" / f"result_{m}_seed17.json"
        if p.is_file():
            out[m] = load_json(p)
    return out


def seg_01(sub: Path, role: str) -> Result:
    pack_sha = insseg_pack_sha()
    models = role_models(role)[1]
    res = _seg_results(sub, models)
    if len(res) < len(models):
        return Result("SEG-01", PENDING, [f"missing segmentation/result_{m}_seed17.json" for m in models if m not in res])
    det, protos = [], accepted_protocol_shas()
    for m, r in res.items():
        errs = schema_errors(r, "seg_result_v1")
        det += [f"{m}: {e}" for e in errs]
        if errs:
            continue
        if r["model"] != m:
            det.append(f"{m}: model field {r['model']}")
        if r["protocol_sha256"] not in protos:
            det.append(f"{m}: protocol_sha256 not accepted")
        if r["environment"]["ultralytics"] != ULTRALYTICS_PIN:
            det.append(f"{m}: ultralytics {r['environment']['ultralytics']} != {ULTRALYTICS_PIN}")
        if set(r["overrides"]) - {"batch", "workers"}:
            det.append(f"{m}: forbidden overrides")
        if pack_sha != "PENDING_PACK_BUILD" and r["dataset_pack_sha256"] != pack_sha:
            det.append(f"{m}: dataset_pack_sha256 != registered ins_seg pack")
    if det:
        return Result("SEG-01", FAIL, det)
    if pack_sha == "PENDING_PACK_BUILD":
        return Result("SEG-01", PENDING, ["results valid but the ins_seg pack sha is not registered in protocol/dataset_registry_v1.json yet"])
    return Result("SEG-01", PASS, [])


def seg_02(sub: Path, role: str) -> Result:
    models = role_models(role)[1]
    res = _seg_results(sub, models)
    if len(res) < len(models):
        return Result("SEG-02", PENDING, ["needs both segmentation results (SEG-01)"])
    det, info = [], []
    for m, r in res.items():
        pc = r.get("metrics_val", {}).get("per_class_mask_mAP50_95", {})
        if set(pc) != set(SEG_CLASSES):
            det.append(f"{m}: per_class_mask_mAP50_95 classes {sorted(pc)} != 8 ins_seg classes")
        info.append(f"{m}: mask mAP50-95 {r.get('metrics_val', {}).get('mask', {}).get('mAP50_95')}")
    return Result("SEG-02", FAIL if det else PASS, det + info)


def _tracking_metrics_schema_errors(r: dict) -> list[str]:
    """Allow botsort in addition to the frozen schema enum (contract file stays untouched)."""
    sch = copy.deepcopy(schema("tracking_metrics_v1"))
    sch.setdefault("properties", {}).setdefault("tracker", {})["enum"] = ["bytetrack", "botsort"]
    return validate(r, sch)[:5]


def trk_01(sub: Path, role: str) -> Result:
    p = sub / "tracking" / "tracking_metrics.json"
    if not p.is_file():
        return Result("TRK-01", PENDING, ["tracking/tracking_metrics.json missing"])
    r = load_json(p)
    errs = _tracking_metrics_schema_errors(r)
    if errs:
        return Result("TRK-01", FAIL, errs)
    tracker = r.get("tracker", "bytetrack")
    if tracker not in ("bytetrack", "botsort"):
        return Result("TRK-01", FAIL, [f"tracker {tracker!r} not bytetrack|botsort"])
    y = sub / "tracking" / f"{tracker}.yaml"
    if not y.is_file():
        return Result("TRK-01", FAIL, [f"tracking/{tracker}.yaml (frozen tracker config) missing"])
    y_sha = sha256(y)
    if y_sha != r["tracker_config_sha256"]:
        return Result("TRK-01", FAIL, [f"tracker_config_sha256 != sha256(tracking/{tracker}.yaml)"])
    m = r["metrics"]
    proto = r.get("tracker_protocol")
    if proto == "v2":
        details_fail: list[str] = []
        model_id = r.get("detector_model_id", "")
        task = "segment" if str(model_id).endswith("-seg") else "detect"
        if task != "detect":
            details_fail.append(f"detector task {task!r} != detect (protocol v2)")
        want_seqs = tracking_report_split()
        if list(r.get("sequences") or []) != want_seqs:
            details_fail.append(f"sequences != protocol report_split ({len(want_seqs)} seqs)")
        if int(r.get("imgsz", -1)) != tracking_detector_imgsz():
            details_fail.append(f"imgsz {r.get('imgsz')} != protocol {tracking_detector_imgsz()}")
        if float(r.get("conf", -1)) != tracking_detector_conf():
            details_fail.append(f"conf {r.get('conf')} != protocol {tracking_detector_conf()}")
        if "half" in r and bool(r.get("half")) != tracking_detector_half():
            details_fail.append(f"half {r.get('half')} != protocol {tracking_detector_half()}")
        if tracker != tracking_tracker_name():
            details_fail.append(f"tracker {tracker!r} != protocol {tracking_tracker_name()!r}")
        if y_sha != tracking_tracker_config_sha():
            details_fail.append("yaml sha != protocol tracker.config_sha256")
        if "metrics_kitti_filtered" not in r:
            details_fail.append("metrics_kitti_filtered missing")
        if details_fail:
            return Result("TRK-01", FAIL, details_fail)
        mf = r["metrics_kitti_filtered"]
        return Result(
            "TRK-01", PASS,
            [f"protocol v2: IDF1_kitti_filtered {mf.get('IDF1')}, MOTA_kitti_filtered {mf.get('MOTA')}, "
             f"ID_switches {mf.get('ID_switches')}; raw IDF1 {m['IDF1']}, MOTA {m['MOTA']}"],
        )
    # Legacy v1: bytetrack, no tracker_protocol
    if tracker == "bytetrack" and proto is None:
        return Result(
            "TRK-01", PASS,
            [f"IDF1 {m['IDF1']}, ID switches {m['ID_switches']}, MOTA {m['MOTA']}, HOTA {m['HOTA']}; "
             f"legacy v1 (superseded by tracking_protocol_v2)"],
        )
    return Result(
        "TRK-01", PASS,
        [f"IDF1 {m['IDF1']}, ID switches {m['ID_switches']}, MOTA {m['MOTA']}, HOTA {m['HOTA']}"],
    )


def _track_files(base: Path) -> dict[str, Path]:
    return {p.parent.name: p for p in sorted(base.glob("*/track_frames.jsonl"))} if base.is_dir() else {}


def _mask_attach_declared(sub: Path) -> bool:
    """True when run_manifest / tracking metadata says masks came from protocol v2 mask_attach."""
    candidates = [sub / "run_manifest.json", sub / "tracking" / "tracking_metrics.json"]
    tracks = sub / "tracks"
    if tracks.is_dir():
        candidates.extend(sorted(tracks.glob("*/run_manifest.json")))
    for p in candidates:
        if not p.is_file():
            continue
        try:
            doc = load_json(p)
        except Exception:  # noqa: BLE001
            continue
        models = doc.get("models")
        if isinstance(models, dict):
            mask = models.get("mask")
            if isinstance(mask, dict) and mask.get("model_id"):
                return True
        if doc.get("mask_attach") is True:
            return True
        if doc.get("mask_source") == "tracking_protocol_v2_mask_attach":
            return True
        mask = doc.get("mask")
        if isinstance(mask, dict) and mask.get("model_id"):
            return True
    return False


def _validate_track_file(
    path: Path, expect_task: str | None, allow_mask_attach: bool = False,
) -> tuple[list[str], dict]:
    """Schema + geometric/temporal consistency of one track_frames.jsonl. Returns (errors, stats)."""
    mapping, tol = class_mapping(), T["bbox_tolerance_px"]
    rows = load_jsonl(path)
    errs: list[str] = []
    if not rows:
        return [f"{path.name}: empty"], {}
    for i, row in enumerate(rows):
        e = schema_errors(row, "track_frame_v1", limit=3)
        if e:
            return [f"line {i + 1}: {x}" for x in e], {}
    ts = [r["timestamp_ns"] for r in rows]
    if any(b <= a for a, b in zip(ts, ts[1:])):
        errs.append("timestamp_ns not strictly increasing")
    ids = [r["frame_id"] for r in rows]
    if len(set(ids)) != len(ids):
        errs.append("duplicate frame_id")
    tasks = {r["model"]["task"] for r in rows}
    if expect_task and tasks != {expect_task}:
        errs.append(f"model.task {sorted(tasks)} != {expect_task}")
    tracked = with_id = 0
    lengths: dict[str, int] = defaultdict(int)
    targets = masked = 0
    for i, r in enumerate(rows):
        w, h = r["image_wh"]
        if sum(r["timing_ms"].values()) <= 0:
            errs.append(f"line {i + 1}: timing_ms all zero (adapter must measure timing)")
        for d in r["detections"]:
            x1, y1, x2, y2 = d["bbox_xyxy_px"]
            where = f"line {i + 1} {d['label']}"
            if not (x2 > x1 and y2 > y1 and x2 <= w + tol and y2 <= h + tol):
                errs.append(f"{where}: bbox {d['bbox_xyxy_px']} invalid for image {w}x{h}")
                continue
            cx, cy = d["contact_point_px"]
            if abs(cx - (x1 + x2) / 2) > tol or abs(cy - y2) > tol:
                errs.append(f"{where}: contact_point_px must be bottom-centre of the box")
            vt = d.get("vehicle_type")
            if vt is not None:  # optional VTC-01 field: only on the head's detector class, only that head's classes
                heads = {c: h for h, spec in load_json(VT_PROTOCOL)["heads"].items() for c in spec["applies_to_detector_classes"]}
                head = heads.get(d["label"])
                if head is None:
                    errs.append(f"{where}: vehicle_type only allowed on {sorted(heads)} detections")
                else:
                    lmap = load_json(VT_PROTOCOL.with_name("vehicle_type_inference_v1.json")).get("output_label_map", {}).get(head, {})
                    allowed = {lmap.get(x, x) for x in load_json(VT_PROTOCOL)["heads"][head]["classes"]}
                    if vt["label"] not in allowed:
                        errs.append(f"{where}: vehicle_type {vt['label']!r} is not a {head} head output {sorted(allowed)}")
            touches = x1 <= tol or y1 <= tol or x2 >= w - tol or y2 >= h - tol
            if d["truncated"] != touches:
                errs.append(f"{where}: truncated={d['truncated']} but box touches border={touches}")
            if BDD_CLASSES[d["class_id"]] != d["label"] or mapping[d["label"]] != d["broad_class"]:
                errs.append(f"{where}: class_id/label/broad_class inconsistent with class_mapping_v1")
            if d["broad_class"] is not None:
                tracked += 1
                if d["track_id"] is not None:
                    with_id += 1
                    lengths[d["track_id"]] += 1
                if r["model"]["task"] == "segment" or allow_mask_attach:
                    targets += 1
                    masked += d["mask"] is not None
            if (
                r["model"]["task"] == "detect"
                and not allow_mask_attach
                and (d["mask"] is not None or d["mask_source"] != "none")
            ):
                errs.append(f"{where}: detect model must emit mask null / mask_source none")
            if d["mask"] is not None:
                if d["mask_source"] != "seg_model":
                    errs.append(f"{where}: mask present but mask_source != seg_model")
                if d["mask"]["format"] == "polygon_px":
                    for poly in d["mask"]["polygons"]:
                        for px, py in poly:
                            if not (x1 - tol <= px <= x2 + tol and y1 - tol <= py <= y2 + tol):
                                errs.append(f"{where}: mask polygon point ({px},{py}) outside its bbox")
                                break
                elif d["mask"]["size_hw"] != [h, w]:
                    errs.append(f"{where}: RLE size_hw {d['mask']['size_hw']} != image [{h},{w}]")
            if len(errs) > 20:
                return errs[:20] + ["... (truncated)"], {}
        for tw in r.get("two_wheelers") or []:
            where = f"line {i + 1} two_wheeler {tw.get('group_id')}"
            members = tw.get("member_indices") or []
            n_det = len(r["detections"])
            bad_idx = [mi for mi in members if not isinstance(mi, int) or mi < 0 or mi >= n_det]
            if bad_idx:
                errs.append(f"{where}: bad member_indices {bad_idx} for {n_det} detections")
                continue
            ux1, uy1, ux2, uy2 = tw["bbox_xyxy_px"]
            for mi in members:
                x1, y1, x2, y2 = r["detections"][mi]["bbox_xyxy_px"]
                if x1 < ux1 - tol or y1 < uy1 - tol or x2 > ux2 + tol or y2 > uy2 + tol:
                    errs.append(f"{where}: union box does not contain member {mi}")
            cx, cy = tw["contact_point_px"]
            if not (ux1 - tol <= cx <= ux2 + tol and uy1 - tol <= cy <= uy2 + tol):
                errs.append(f"{where}: contact_point_px outside union bbox")
            if len(errs) > 20:
                return errs[:20] + ["... (truncated)"], {}
    stats = {"frames": len(rows), "range_targets": tracked,
             "track_id_ratio": with_id / tracked if tracked else None,
             "median_track_length": statistics.median(lengths.values()) if lengths else None,
             "mask_ratio": masked / targets if targets else None, "task": sorted(tasks)}
    return errs, stats


def out_01(sub: Path, role: str) -> Result:
    files = _track_files(sub / "tracks")
    det_f = {m: p for m, p in files.items() if m in DET_MODELS}
    seg_f = {m: p for m, p in files.items() if m in SEG_MODELS}
    attach = _mask_attach_declared(sub)
    if not det_f or (not seg_f and not attach):
        return Result("OUT-01", PENDING, ["need tracks/<det model>/track_frames.jsonl and tracks/<seg model>/track_frames.jsonl"])
    det = []
    for m, p in files.items():
        if m not in DET_MODELS + SEG_MODELS:
            det.append(f"tracks/{m}: unknown model folder")
            continue
        allow = attach and m in DET_MODELS
        e, _ = _validate_track_file(p, "segment" if m in SEG_MODELS else "detect", allow_mask_attach=allow)
        det += [f"{m}: {x}" for x in e]
    return Result("OUT-01", FAIL if det else PASS, det or [f"validated {sorted(files)}"])


def out_02(sub: Path, role: str) -> Result:
    files = _track_files(sub / "tracks")
    if not files:
        return Result("OUT-02", PENDING, ["no tracks/*/track_frames.jsonl"])
    attach = _mask_attach_declared(sub)
    det, info = [], []
    for m, p in files.items():
        allow = attach and m in DET_MODELS
        e, st = _validate_track_file(p, None, allow_mask_attach=allow)
        if e:
            det.append(f"{m}: consistency errors (see OUT-01)")
            continue
        info.append(f"{m}: {st}")
        if st["track_id_ratio"] is not None and st["track_id_ratio"] < T["track_id_ratio_min"]:
            det.append(f"{m}: track_id on {st['track_id_ratio']:.3f} of range targets < {T['track_id_ratio_min']}")
        if st["median_track_length"] is not None and st["median_track_length"] < T["median_track_length_min"]:
            det.append(f"{m}: median track length {st['median_track_length']} < {T['median_track_length_min']} frames")
    return Result("OUT-02", FAIL if det else PASS, det + info)


def out_03(sub: Path, role: str) -> Result:
    files = _track_files(sub / "tracks")
    seg_f = {m: p for m, p in files.items() if m in SEG_MODELS}
    attach = _mask_attach_declared(sub)
    # Protocol v2: detect tracks may carry seg masks via mask_attach (run_manifest.models.mask).
    det_attach_f: dict[str, Path] = {}
    if attach:
        preferred = None
        man = sub / "run_manifest.json"
        if man.is_file():
            try:
                preferred = ((load_json(man).get("models") or {}).get("det") or {}).get("model_id")
            except Exception:  # noqa: BLE001
                preferred = None
        if preferred is None:
            tm = sub / "tracking" / "tracking_metrics.json"
            if tm.is_file():
                try:
                    preferred = load_json(tm).get("detector_model_id")
                except Exception:  # noqa: BLE001
                    preferred = None
        for m, p in files.items():
            if m not in DET_MODELS:
                continue
            if preferred is None or m == preferred:
                det_attach_f[m] = p
    candidates = {**seg_f, **det_attach_f}
    if not candidates:
        return Result("OUT-03", PENDING, ["no segmentation track_frames.jsonl"])
    det, info = [], []
    for m, p in candidates.items():
        allow = attach and m in DET_MODELS
        expect = "segment" if m in SEG_MODELS else "detect"
        e, st = _validate_track_file(p, expect, allow_mask_attach=allow)
        if e:
            det.append(f"{m}: invalid file (see OUT-01)")
            continue
        r = st["mask_ratio"]
        info.append(f"{m}: mask on {r} of range targets" + (" (mask_attach)" if allow else ""))
        if r is None or r < T["seg_mask_ratio_min"]:
            det.append(f"{m}: mask ratio {r} < {T['seg_mask_ratio_min']}")
    return Result("OUT-03", FAIL if det else PASS, det + info)


def rt_01(sub: Path, role: str) -> Result:
    p = sub / "latency" / "latency.json"
    if not p.is_file():
        return Result("RT-01", PENDING, ["latency/latency.json (benchmark_latency.py output) missing"])
    r = load_json(p)
    if r.get("schema") != "object-rv2-latency-v1":
        return Result("RT-01", FAIL, ["latency.json schema != object-rv2-latency-v1"])
    models = r.get("models", {})
    missing = [m for m in DET_MODELS + SEG_MODELS if m not in models]
    if missing:
        return Result("RT-01", PENDING, [f"latency missing for {missing} (all 5 must be measured in one run)"])
    det, info = [], [f"gpu in report: {r.get('environment', {}).get('gpu')}"]
    for m in DET_MODELS + SEG_MODELS:
        p95 = models[m]["total"]["p95"]
        info.append(f"{m}: total p95 {p95} ms")
        if p95 > T["model_total_p95_ms_max"]:
            det.append(f"{m}: total p95 {p95} ms > {T['model_total_p95_ms_max']}")
    return final_or_provisional(sub, not det, det + info, "RT-01")


# ----------------------------------------------------------------------------------------------------- Khang
def dep_01(sub: Path, role: str) -> Result:
    p = sub / "depth" / "depth_frames.jsonl"
    if not p.is_file():
        return Result("DEP-01", PENDING, ["depth/depth_frames.jsonl missing"])
    rows = load_jsonl(p)
    det = []
    for i, r in enumerate(rows):
        det += [f"line {i + 1}: {e}" for e in schema_errors(r, "depth_frame_v1", limit=3)]
        f = sub / "depth" / r.get("depth", {}).get("path", "")
        if f.is_file() and sha256(f) != r["depth"]["sha256"]:
            det.append(f"line {i + 1}: depth file sha256 mismatch")
        if len(det) > 20:
            break
    ts = [r.get("timestamp_ns", 0) for r in rows]
    if any(b <= a for a, b in zip(ts, ts[1:])):
        det.append("timestamp_ns not strictly increasing")
    return Result("DEP-01", FAIL if det else PASS, det or [f"{len(rows)} depth frames"])


def fus_01(sub: Path, role: str) -> Result:
    p = sub / "fusion" / "size_prior_v1.json"
    if not p.is_file():
        return Result("FUS-01", PENDING, ["fusion/size_prior_v1.json missing (fill contracts/size_prior_v1.template.json)"])
    r = load_json(p)
    det = []
    if r.get("schema") != "size-prior-v1" or r.get("status") != "filled":
        det.append("schema must be size-prior-v1 and status 'filled'")
    for c in ("car", "truck", "bus", "person", "bicycle", "motorcycle"):
        e = r.get("classes", {}).get(c)
        if not e:
            det.append(f"{c}: missing")
            continue
        for k in ("length_m", "width_m", "height_m", "sigma_m"):
            v = e.get(k)
            if not isinstance(v, (int, float)) or v <= 0:
                det.append(f"{c}.{k} must be > 0 (got {v})")
        if len(str(e.get("citation", "")).strip()) < 10 or "http" not in str(e.get("citation", "")):
            det.append(f"{c}: citation must include a URL")
    for c, e in (r.get("vehicle_types") or {}).items():  # optional type-specific priors (vehicle_type from VTC-01)
        for k in ("length_m", "width_m", "height_m", "sigma_m"):
            v = e.get(k)
            if not isinstance(v, (int, float)) or v <= 0:
                det.append(f"vehicle_types.{c}.{k} must be > 0 (got {v})")
        if len(str(e.get("citation", "")).strip()) < 10 or "http" not in str(e.get("citation", "")):
            det.append(f"vehicle_types.{c}: citation must include a URL")
    return Result("FUS-01", FAIL if det else PASS, det)


def _check_range_risk_rows(rows: list[dict]) -> list[str]:
    det: list[str] = []
    last: dict[str, int] = {}
    stale = T["stale_ms"]
    for i, r in enumerate(rows):
        where = f"line {i + 1}"
        e = schema_errors(r, "track_range_risk_v1", limit=3)
        if e:
            det += [f"{where}: {x}" for x in e]
            continue
        tid = r["track_id"]
        if tid in last and r["timestamp_ns"] <= last[tid]:
            det.append(f"{where}: track {tid} timestamps not strictly increasing")
        last[tid] = r["timestamp_ns"]
        for name, c in r["cues"].items():
            if (c["value_m"] is None) != (c["sigma_m"] is None):
                det.append(f"{where}: cue {name} value/sigma must both be null or both set")
            if c["value_m"] is None and not c["reason_codes"]:
                det.append(f"{where}: cue {name} abstained without reason_codes")
        age = r["depth_age_ms"]
        if age is None or age > stale:
            for name in ("mask_median", "box_core_median", "box_full_median"):
                if r["cues"][name]["value_m"] is not None:
                    det.append(f"{where}: depth cue {name} used with stale/missing depth (age {age} ms > {stale})")
        f = r["fused"]
        if f["range_longitudinal_m"] is None:
            if not f["reason_codes"]:
                det.append(f"{where}: fused range abstained without reason_codes")
        elif not f["valid_cues"] or f["range_sigma_m"] is None:
            det.append(f"{where}: fused range set without valid_cues / sigma")
        t = r["ttc"]
        if t["ttc_seconds"] is not None and not (t["relative_speed_mps"] or 0) > 0:
            det.append(f"{where}: ttc set but relative_speed_mps is not closing (> 0)")
        if t["ttc_seconds"] is not None and t["history_len"] < 2:
            det.append(f"{where}: ttc set with history_len < 2")
        if r["risk"]["in_ego_path"] is not True and r["risk"]["level"] != "safe":
            det.append(f"{where}: risk level {r['risk']['level']} while in_ego_path={r['risk']['in_ego_path']} (fail-closed requires safe)")
        if r["lane_relation"]["relation"] == "UNKNOWN" and r["risk"]["in_ego_path"] is not None:
            det.append(f"{where}: lane relation UNKNOWN must give in_ego_path null")
        if r["risk"]["presentation"] != "OFF":
            det.append(f"{where}: presentation must stay OFF in protocol v1")
        if len(det) > 20:
            return det[:20] + ["... (truncated)"]
    return det


def fus_02(sub: Path, role: str) -> Result:
    p = sub / "fusion" / "track_range_risk.jsonl"
    if not p.is_file():
        return Result("FUS-02", PENDING, ["fusion/track_range_risk.jsonl missing"])
    rows = load_jsonl(p)
    if not rows:
        return Result("FUS-02", FAIL, ["empty"])
    det = _check_range_risk_rows(rows)
    return Result("FUS-02", FAIL if det else PASS, det or [f"{len(rows)} track-frame rows, {len({r['track_id'] for r in rows})} tracks"])


def fus_03(sub: Path, role: str) -> Result:
    p = sub / "fusion" / "distance_eval.json"
    if not p.is_file():
        return Result("FUS-03", PENDING, ["fusion/distance_eval.json missing (CARLA ground-truth ablation)"])
    r = load_json(p)
    errs = schema_errors(r, "distance_eval_v1")
    if errs:
        return Result("FUS-03", FAIL, errs)
    sp = sub / "fusion" / "size_prior_v1.json"
    if sp.is_file() and sha256(sp) != r["size_prior_sha256"]:
        return Result("FUS-03", FAIL, ["size_prior_sha256 does not match fusion/size_prior_v1.json"])
    ms = r["methods"]
    best = min(ms, key=lambda k: ms[k]["MAE_m"])
    info = [f"{k}: MAE {v['MAE_m']} m, AbsRel {v['AbsRel']}, coverage {v['coverage']}, n {v['n']}" for k, v in ms.items()]
    return Result("FUS-03", PASS, info + [f"lowest MAE: {best} (reported, not gated)"])


# ----------------------------------------------------------------------------------------------------- integration
def int_01(sub: Path, role: str) -> Result:
    p = sub / "parallel" / "parallel_D.json"
    if not p.is_file():
        return Result("INT-01", PENDING, ["parallel/parallel_D.json (parallel_runner report, config D) missing"])
    r = load_json(p)
    det = []
    if r.get("schema") != "object-rv2-parallel-v3" or r.get("dummy") is not False:
        return Result("INT-01", FAIL, ["schema must be object-rv2-parallel-v3 and dummy false"])
    depth = [m for m in r.get("models", []) if m.startswith("depth")]
    obj = [m for m in r.get("models", []) if m.startswith("object")]
    lane = [m for m in r.get("models", []) if m.startswith("lane")]
    if not (depth and obj and lane):
        det.append(f"report must contain lane, object and depth backends (got {r.get('models')})")
    if depth and r.get("every", {}).get(depth[0]) != T["depth_every_n"]:
        det.append(f"depth must run every {T['depth_every_n']} frames (config D)")
    if r.get("source_fps") != T["source_fps"] or r.get("stale_ms") != T["stale_ms"]:
        det.append(f"source_fps/stale_ms must be {T['source_fps']}/{T['stale_ms']}")
    par = r.get("runs", {}).get("parallel")
    if not par:
        return Result("INT-01", FAIL, det + ["runs.parallel missing"])
    drop = par["dropped_frames"] / max(par["offered_frames"], 1)
    checks = [(par["throughput_fps"] >= T["throughput_fps_min"], f"throughput {par['throughput_fps']} FPS (min {T['throughput_fps_min']})"),
              (drop <= T["dropped_frame_ratio_max"], f"dropped ratio {drop:.4f} (max {T['dropped_frame_ratio_max']})"),
              (par["e2e_ms_from_capture"]["p95"] <= T["e2e_p95_ms_max"], f"e2e p95 {par['e2e_ms_from_capture']['p95']} ms (max {T['e2e_p95_ms_max']})"),
              (r.get("gpu_peak_allocated_mb_torch", 1e9) <= T["peak_vram_mb_max"], f"peak VRAM {r.get('gpu_peak_allocated_mb_torch')} MB (max {T['peak_vram_mb_max']})")]
    det += [msg for ok, msg in checks if not ok]
    info = [msg for ok, msg in checks if ok]
    lane_prov = r.get("backend_info", {}).get(lane[0] if lane else "", {}).get("onnx_providers_active", [])
    if lane and (not lane_prov or lane_prov[0] != "CUDAExecutionProvider"):
        det.append(f"lane ONNX not on CUDA EP (active {lane_prov}) - silent CPU fallback")
    return final_or_provisional(sub, not det, det + info, "INT-01")


def int_02(sub: Path, role: str) -> Result:
    tf, rr = sub / "parallel" / "track_frames.jsonl", sub / "parallel" / "track_range_risk.jsonl"
    if not tf.is_file() or not rr.is_file():
        return Result("INT-02", PENDING, ["parallel/track_frames.jsonl and parallel/track_range_risk.jsonl from the same parallel run are required"])
    parallel_d = sub / "parallel" / "parallel_D.json"
    parallel_doc = load_json(parallel_d) if parallel_d.is_file() else {}
    mask_meta = ((parallel_doc.get("models_meta") or {}).get("mask") or {})
    allow = _mask_attach_declared(sub) or bool(mask_meta.get("model_id"))
    e, st = _validate_track_file(tf, None, allow_mask_attach=allow)
    det = [f"track_frames: {x}" for x in e]
    rows = load_jsonl(rr)
    det += [f"track_range_risk: {x}" for x in _check_range_risk_rows(rows)]
    frames = {r["frame_id"] for r in load_jsonl(tf)}
    orphan = {r["frame_id"] for r in rows} - frames
    if orphan:
        det.append(f"{len(orphan)} track_range_risk frame_ids not present in track_frames")
    return Result("INT-02", FAIL if det else PASS, det or [f"{st.get('frames')} frames, {len(rows)} track rows"])


def vtc_01(sub: Path, role: str) -> Result:
    """Vehicle body-type classifiers (car head + truck head): pinned env, vehicle_type_protocol_v1.json, registered packs,
    honest per-class accuracy on unseen models. The superseded v1 single classifier (schema v1) does not count."""
    models = role_vt_models(role)
    res = {m: load_json(sub / "vehicle_type" / f"result_{m}_seed17.json") for m in models
           if (sub / "vehicle_type" / f"result_{m}_seed17.json").is_file()}
    if len(res) < len(models):
        return Result("VTC-01", PENDING, [f"missing vehicle_type/result_{m}_seed17.json" for m in models if m not in res])
    det, info, pending = [], [], []
    vt_proto = sha256(VT_PROTOCOL)
    for m, r in res.items():
        head = vt_head(m)
        if r.get("schema") != "vehicle-type-result-v2" or r.get("model") != m or r.get("smoke") is not False:
            det.append(f"{m}: schema must be vehicle-type-result-v2, model {m}, smoke false")
            continue
        if r.get("protocol_sha256") != vt_proto:
            det.append(f"{m}: protocol_sha256 != protocol/vehicle_type_protocol_v1.json")
        if r.get("environment", {}).get("ultralytics") != ULTRALYTICS_PIN:
            det.append(f"{m}: ultralytics != {ULTRALYTICS_PIN}")
        if set(r.get("overrides", {})) - {"batch", "workers"}:
            det.append(f"{m}: forbidden overrides")
        pack_sha = vt_pack_sha(m)
        if pack_sha == "PENDING_PACK_BUILD":
            pending.append(f"{m}: {head['pack_registry_key']} sha not registered yet")
        elif r.get("dataset_pack_sha256") != pack_sha:
            det.append(f"{m}: dataset_pack_sha256 != registered {head['pack_registry_key']}")
        mv, classes = r.get("metrics_val", {}), r.get("classes", [])
        if classes != head["classes"]:
            det.append(f"{m}: classes {classes} != protocol {head['classes']}")
        top1 = mv.get("top1")
        if not isinstance(top1, (int, float)) or not 0 <= top1 <= 1:
            det.append(f"{m}: metrics_val.top1 invalid ({top1})")
        pca, n = mv.get("per_class_accuracy", {}), mv.get("per_class_n", {})
        if not classes or set(pca) != set(classes) or set(n) != set(classes) or min(n.values() or [0]) < 1:
            det.append(f"{m}: per_class_accuracy / per_class_n must cover every class with >= 1 val image")
        cm = mv.get("confusion_matrix")
        if not (isinstance(cm, list) and len(cm) == len(classes) and all(len(row) == len(classes) for row in cm)):
            det.append(f"{m}: confusion_matrix must be {len(classes)}x{len(classes)}")
        if len(str(r.get("best_pt", {}).get("sha256", ""))) != 64:
            det.append(f"{m}: best_pt.sha256 missing")
        info.append(f"{m}: top1 {top1}, worst class {min(pca, key=pca.get) if pca else None}")
    if det:
        return Result("VTC-01", FAIL, det)
    if pending:
        return Result("VTC-01", PENDING, pending + info)
    return Result("VTC-01", PASS, info)

REGISTRY: dict[str, list[tuple[str, Callable[[Path, str], Result]]]] = {
    "triet": [("ART-01", art_01), ("ENV-01", env_01), ("DET-01", det_01), ("DET-02", det_02), ("SEG-01", seg_01),
              ("SEG-02", seg_02), ("VTC-01", vtc_01), ("TRK-01", trk_01), ("OUT-01", out_01), ("OUT-02", out_02),
              ("OUT-03", out_03), ("RT-01", rt_01)],
    "khang": [("ART-01", art_01), ("ENV-01", env_01), ("DEP-01", dep_01), ("FUS-01", fus_01), ("FUS-02", fus_02),
              ("FUS-03", fus_03)],
    "integration": [("ART-01", art_01), ("ENV-01", env_01), ("INT-01", int_01), ("INT-02", int_02)],
}
# One role per machine branch: only the models assigned in protocol/machine_assignment_v1.json are required.
_ALL = {"ART-01": art_01, "ENV-01": env_01, "DET-01": det_01, "DET-02": det_02, "SEG-01": seg_01, "SEG-02": seg_02, "VTC-01": vtc_01,
        "TRK-01": trk_01, "OUT-01": out_01, "OUT-02": out_02, "OUT-03": out_03}
for _m in MACHINE_ROLES:
    _reqs = ["ART-01", "ENV-01"] + load_json(ASSIGNMENT)["machines"][_m]["requirements"]
    REGISTRY[_m] = [(r, _ALL[r]) for r in _reqs]
