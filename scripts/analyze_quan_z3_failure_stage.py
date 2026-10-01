"""Evaluator-only decomposition: RoadLine pixels missed by model vs decoder."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from scripts.export_quan_lane_onnx import linux_path
from scripts.quan_z_roadline_model import SmallUNet
from scripts.validate_quan_carla_roadline_dynamic import sha


def _pixel_row_recall(pred: np.ndarray, side: np.ndarray, *, tolerance_px: int) -> float:
    visible = np.any(side, axis=1)
    if not visible.any():
        raise RuntimeError("missing evaluator reference")
    expanded = cv2.dilate(pred.astype(np.uint8), np.ones((1, 2*tolerance_px+1),
                                                       dtype=np.uint8)) > 0
    aligned = np.any(expanded & side, axis=1)
    return float(np.count_nonzero(aligned & visible) / np.count_nonzero(visible))


def analyze(selection_path: Path, validation_lock_path: Path, refs_path: Path,
            score_path: Path, q0_path: Path, output_dir: Path) -> dict:
    if output_dir.exists() or not torch.cuda.is_available():
        raise RuntimeError("Z3 forensic output exists or GPU unavailable")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    lock = json.loads(validation_lock_path.read_text(encoding="utf-8"))
    refs = json.loads(refs_path.read_text(encoding="utf-8"))
    score = json.loads(score_path.read_text(encoding="utf-8"))
    q0 = json.loads(q0_path.read_text(encoding="utf-8"))
    if (selection.get("status") != "VALIDATION_SELECTED_CHECKPOINT_FROZEN"
            or selection.get("lock_sha256") != sha(validation_lock_path)
            or refs.get("record_count") != 60
            or score.get("status") != "NO_GO_DEVELOPMENT"
            or score.get("record_count") != 60):
        raise RuntimeError("Z3 forensic source mismatch")
    checkpoint = next(item for item in lock["checkpoints"]
                      if item["epoch"] == selection["selection"]["epoch"])
    checkpoint_path = linux_path(checkpoint["path"])
    if sha(checkpoint_path) != checkpoint["sha256"]:
        raise RuntimeError("Z3 forensic checkpoint drift")
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = SmallUNet().cuda().eval()
    model.load_state_dict(state["model"], strict=True)
    scored = {}
    raw_path = linux_path(score["records_path"])
    if sha(raw_path) != score["records_sha256"]:
        raise RuntimeError("Z3 forensic score record drift")
    for line in raw_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        scored[(row["source"], row["sample_id"])] = row
    output_dir.mkdir(parents=True)
    rows = []
    for ref in refs["records"]:
        key = (ref["source"], ref["sample_id"])
        if key not in scored:
            raise RuntimeError("Z3 forensic score coverage mismatch")
        rgb_path = linux_path(ref["rgb_path"])
        if sha(rgb_path) != ref["rgb_sha256"]:
            raise RuntimeError("Z3 forensic RGB hash mismatch")
        bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
        rgb = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (800, 288),
                         interpolation=cv2.INTER_AREA)
        array = np.ascontiguousarray(rgb.transpose(2, 0, 1))[None].astype(np.float32) / 255
        with torch.no_grad():
            prob = torch.sigmoid(model(torch.from_numpy(array).cuda()))[0, 0].cpu().numpy()
        upsampled = cv2.resize(prob, (1640, 590), interpolation=cv2.INTER_LINEAR)
        binary = upsampled >= selection["selection"]["threshold"]
        side_stats = {}
        for side, item in ref["side_masks"].items():
            path = linux_path(item["path"])
            if sha(path) != item["sha256"]:
                raise RuntimeError("Z3 forensic side mask drift")
            mask = np.asarray(Image.open(path).convert("L")) == 255
            recall = _pixel_row_recall(binary, mask,
                                       tolerance_px=int(q0["metric"]["row_distance_px_max"]))
            matched = side in scored[key]["matched_sides"]
            side_stats[side] = {"pixel_row_recall_at_q0_tolerance": recall,
                                "proposal_matched": matched,
                                "failure_stage": ("MATCHED" if matched else
                                  "MODEL_PIXEL_MISS" if recall < q0["metric"][
                                      "min_paint_row_recall"] else "DECODER_OR_GEOMETRY_MISS")}
        row = {"source": ref["source"], "sample_id": ref["sample_id"],
               "frame_index": ref["frame_index"], "sides": side_stats,
               "binary_predicted_pixel_count": int(binary.sum())}
        if ref["frame_index"] in (0, 15, 29):
            path = output_dir / f"{ref['source']}_{ref['frame_index']:02d}_binary.png"
            Image.fromarray(binary.astype(np.uint8)*255).save(path)
            row["binary_path"] = str(path)
            row["binary_sha256"] = sha(path)
        rows.append(row)
    if len(rows) != 60:
        raise RuntimeError("Z3 forensic coverage mismatch")
    summaries = {}
    for source in ("Town04_road5", "Town05_road19"):
        summaries[source] = {side: dict(Counter(
            row["sides"][side]["failure_stage"] for row in rows
            if row["source"] == source)) for side in ("left", "right")}
    report = {"schema": "quan-z3-model-vs-decoder-failure-stage-v1",
              "status": "DEVELOPMENT_FORENSIC_ONLY",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "selection_sha256": sha(selection_path),
              "validation_lock_sha256": sha(validation_lock_path),
              "refs_sha256": sha(refs_path), "score_sha256": sha(score_path),
              "q0_sha256": sha(q0_path), "script_sha256": sha(Path(__file__)),
              "record_count": len(rows), "summaries": summaries, "rows": rows,
              "predictor_inputs": ["RGB"], "evaluator_only_inputs": ["side masks"],
              "warning_enabled": False}
    (output_dir / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("selection", "validation-lock", "refs", "score", "q0", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.selection, args.validation_lock, args.refs,
                     args.score, args.q0, args.output_dir)
    print(json.dumps(result["summaries"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
