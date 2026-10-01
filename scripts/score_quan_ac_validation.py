"""Score all AC checkpoints/thresholds on locked AA development, then freeze selection."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image
import torch

from scripts.evaluate_quan_town05_ego_side import assess_methods
from scripts.export_quan_lane_onnx import linux_path
from scripts.quan_ac_instance_model import SmallUNetSide
from scripts.validate_quan_carla_roadline_dynamic import sha


def _tensor(path: Path) -> torch.Tensor:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None or bgr.shape[:2] != (590, 1640):
        raise RuntimeError("AC validation RGB decode/shape mismatch")
    rgb = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (800, 288),
                     interpolation=cv2.INTER_AREA)
    arr = np.ascontiguousarray(rgb.transpose(2, 0, 1)).astype(np.float32)/255
    return torch.from_numpy(arr[None]).cuda()


def _row_trace(probability: np.ndarray, threshold: float) -> dict | None:
    enlarged = cv2.resize(probability.astype(np.float32), (1640, 590),
                          interpolation=cv2.INTER_LINEAR)
    binary = enlarged >= threshold
    points = []
    for y in range(590):
        xs = np.flatnonzero(binary[y])
        if len(xs):
            points.append([float(np.median(xs)), float(y)])
    if len(points) < 8:
        return None
    return {"pixel_points": points, "track_observations": len(points),
            "observed_y_range": [points[0][1], points[-1][1]],
            "visible_support_rows": len(points)}


def score(protocol_path: Path, training_path: Path, output_dir: Path) -> dict:
    if os.name != "posix" or output_dir.exists() or not torch.cuda.is_available():
        raise RuntimeError("AC validation requires WSL CUDA and new run_id")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    training = json.loads(training_path.read_text(encoding="utf-8"))
    if (protocol.get("status") != "LOCKED_BEFORE_TRAINING"
            or training.get("status") != "TRAINING_COMPLETE_SELECTION_PENDING"
            or training.get("epochs_completed") != 12
            or training.get("protocol_sha256") != sha(protocol_path)):
        raise RuntimeError("AC validation source status mismatch")
    for item in protocol["sources"].values():
        if sha(linux_path(item["path"])) != item["sha256"]:
            raise RuntimeError("AC validation locked source drift")
    ref_item = protocol["sources"]["aa_reference"]
    refs = json.loads(linux_path(ref_item["path"]).read_text(encoding="utf-8"))
    if refs.get("record_count") != 60:
        raise RuntimeError("AC reference coverage mismatch")
    # Q0 metric is carried by the locked Z evaluator source, not inferred here.
    zlock = json.loads(linux_path(protocol["sources"]["z_lock"]["path"])
                       .read_text(encoding="utf-8"))
    y_source = zlock["sources"]["y_lock"]
    y_path = linux_path(y_source["path"])
    if sha(y_path) != y_source["sha256"]:
        raise RuntimeError("AC evaluator lock drift")
    y = json.loads(y_path.read_text(encoding="utf-8"))
    q0_item = y["files"]["q0"]
    q0_file = linux_path(q0_item["path"])
    if sha(q0_file) != q0_item["sha256"]:
        raise RuntimeError("AC Q0 drift")
    q0 = json.loads(q0_file.read_text(encoding="utf-8"))
    thresholds = {key: q0["metric"][key] for key in (
        "row_distance_px_max", "min_visible_overlap_rows", "min_paint_row_recall",
        "min_conditional_alignment")}
    images = []
    for ref in refs["records"]:
        rgb_path = linux_path(ref["rgb_path"])
        if sha(rgb_path) != ref["rgb_sha256"]:
            raise RuntimeError("AC RGB source drift")
        masks = {}
        for side, source in ref["side_masks"].items():
            path = linux_path(source["path"])
            if sha(path) != source["sha256"]:
                raise RuntimeError("AC evaluator mask drift")
            masks[side] = np.asarray(Image.open(path).convert("L")) == 255
        images.append((ref, _tensor(rgb_path), masks))
    if len(images) != 60:
        raise RuntimeError("AC validation image count mismatch")
    output_dir.mkdir(parents=True)
    raw = output_dir / "validation_records.jsonl"
    summaries = []
    with raw.open("x", encoding="utf-8") as stream:
        for checkpoint in training["metrics"]:
            path = linux_path(checkpoint["checkpoint_path"])
            if sha(path) != checkpoint["checkpoint_sha256"]:
                raise RuntimeError("AC checkpoint hash drift")
            state = torch.load(path, map_location="cpu", weights_only=True)
            if (state["epoch"] != checkpoint["epoch"]
                    or state["protocol_sha256"] != sha(protocol_path)):
                raise RuntimeError("AC checkpoint provenance drift")
            model = SmallUNetSide().cuda().eval()
            model.load_state_dict(state["model"], strict=True)
            with torch.no_grad():
                for _, tensor, _ in images[:20]:
                    model(tensor)
                torch.cuda.synchronize()
            frame_outputs = []
            for ref, tensor, masks in images:
                t0 = time.perf_counter_ns()
                with torch.no_grad():
                    probability = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()
                torch.cuda.synchronize()
                t1 = time.perf_counter_ns()
                frame_outputs.append((ref, masks, probability, (t1-t0)/1e6))
            for threshold in protocol["decoder"]["threshold_grid"]:
                group = defaultdict(list)
                for ref, masks, probability, model_ms in frame_outputs:
                    t0 = time.perf_counter_ns()
                    candidates = [candidate for side_index in (1, 2)
                                  if (candidate := _row_trace(probability[side_index], threshold))]
                    t1 = time.perf_counter_ns()
                    assessed = assess_methods(candidates,
                                              {"all": list(range(len(candidates)))},
                                              masks["left"], masks["right"],
                                              thresholds=thresholds)["all"]
                    row = {"epoch": checkpoint["epoch"], "threshold": threshold,
                           "route": ref["route"], "sample_id": ref["sample_id"],
                           "frame_index": ref["frame_index"],
                           "rgb_sha256": ref["rgb_sha256"],
                           "candidate_count": len(candidates), "candidates": candidates,
                           "matched_sides": assessed["matched_sides"],
                           "unknown_candidate_count": assessed["unknown_candidate_count"],
                           "shifted_match_count": assessed["shifted_match_count"],
                           "assessments": assessed["assessments"],
                           "model_ms": model_ms, "decode_ms": (t1-t0)/1e6,
                           "total_ms": model_ms+(t1-t0)/1e6}
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    group[ref["route"]].append(row)
                for route, rows in group.items():
                    if len(rows) != 30:
                        raise RuntimeError("AC validation per-route coverage mismatch")
                    summaries.append({"epoch": checkpoint["epoch"],
                                      "checkpoint_sha256": checkpoint["checkpoint_sha256"],
                                      "threshold": threshold, "route": route,
                                      "frames": len(rows),
                                      "two_side_frames": sum(len(r["matched_sides"]) == 2 for r in rows),
                                      "unknown_candidates": sum(r["unknown_candidate_count"] for r in rows),
                                      "shifted_match_total": sum(r["shifted_match_count"] for r in rows),
                                      "p95_total_latency_ms": float(np.percentile(
                                          [r["total_ms"] for r in rows], 95))})
            del model
            torch.cuda.empty_cache()
    if len(summaries) != 48:
        raise RuntimeError("AC validation grid incomplete")
    routes = sorted({row["route"] for row in summaries})
    scored = []
    for epoch in range(1, 13):
        for threshold in protocol["decoder"]["threshold_grid"]:
            items = [r for r in summaries if r["epoch"] == epoch
                     and r["threshold"] == threshold]
            if len(items) != 2 or {r["route"] for r in items} != set(routes):
                raise RuntimeError("AC candidate grid mismatch")
            scored.append((min(r["two_side_frames"] for r in items),
                           sum(r["two_side_frames"] for r in items),
                           -sum(r["unknown_candidates"] for r in items),
                           -epoch, -threshold, items))
    selected = max(scored) [-1]
    gate = protocol["gate_before_unseen_confirmation"]
    aa_baseline = json.loads(linux_path(protocol["sources"]["ab_decision"]["path"])
                             .read_text(encoding="utf-8"))["baseline"]["summaries"]
    eligible = all(
        row["two_side_frames"] >= gate["min_two_side_frames_each_aa_route"]
        and row["unknown_candidates"] <= aa_baseline[row["route"]]["unknown_candidates"]
        and row["p95_total_latency_ms"] <= gate["p95_total_latency_ms_max"]
        for row in selected)
    eligible = eligible and sum(row["shifted_match_total"] for row in selected) <= gate["shifted_match_total_max"]
    result = {"schema": "quan-ac2-development-selection-v1",
              "status": "DEVELOPMENT_GATE_PASS_CONFIRMATION_ELIGIBLE" if eligible else "NO_GO_DEVELOPMENT",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "protocol_sha256": sha(protocol_path),
              "training_report_sha256": sha(training_path),
              "script_sha256": sha(Path(__file__)),
              "record_count": 12*2*60,
              "raw_records_path": str(raw), "raw_records_sha256": sha(raw),
              "summaries": summaries, "selection": selected,
              "selection_checkpoint_frozen": True,
              "confirmation_allowed": eligible,
              "predictor_inputs": ["RGB"], "warning_enabled": False,
              "claim_scope": "AA routes reused as development, not unseen confirmation"}
    (output_dir / "selection.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = score(args.protocol, args.training, args.output_dir)
    print(json.dumps({"status": result["status"], "selection": result["selection"],
                      "confirmation_allowed": result["confirmation_allowed"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
