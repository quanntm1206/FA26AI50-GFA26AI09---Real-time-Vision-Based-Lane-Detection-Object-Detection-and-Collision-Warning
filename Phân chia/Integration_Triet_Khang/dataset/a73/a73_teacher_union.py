"""Fuse pooled detector boxes into one teacher stream (weighted boxes fusion).

Usage:
  python a73_teacher_union.py --preds pool_preds.jsonl --models d1_rfs ft960 --iou 0.6 --out teacher.jsonl

Clusters are class-agnostic. Boxes are considered greedy by confidence. A box joins a
cluster when its IoU with that cluster's current fused box is >= --iou and the cluster
does not already contain a box from the same model. The fused box is the
confidence-weighted mean of its members. The label is the argmax of summed confidence.
Fused confidence is the sum of member confidences divided by the number of listed models,
so a box seen by only one of two models keeps half its confidence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from a73_eval_review import iou_xyxy
from a73_silver_pack import BDD_10, refuse_overwrite


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _bdd_pos(label: str) -> int:
    try:
        return BDD_10.index(label)
    except ValueError:
        return len(BDD_10)


def _weighted_xyxy(members: list[dict]) -> list[float]:
    weight = sum(float(member["confidence"]) for member in members)
    if weight <= 0:
        count = float(len(members))
        return [round(sum(float(member["xyxy"][i]) for member in members) / count, 6) for i in range(4)]
    return [
        round(sum(float(member["confidence"]) * float(member["xyxy"][i]) for member in members) / weight, 6)
        for i in range(4)
    ]


def _vote_label(members: list[dict]) -> str:
    scores: dict[str, float] = {}
    for member in members:
        label = str(member["label"])
        scores[label] = scores.get(label, 0.0) + float(member["confidence"])
    return max(scores, key=lambda label: (scores[label], -_bdd_pos(label)))


def cluster_frame(boxes: list[dict], iou_thr: float, n_models: int) -> list[dict]:
    """Fuse ``boxes`` (each has model, label, confidence, xyxy). ``n_models`` is the denominator."""
    if n_models <= 0:
        raise SystemExit("n_models must be positive")
    ordered = sorted(
        boxes,
        key=lambda box: (-float(box["confidence"]), str(box.get("model", "")), str(box.get("label", ""))),
    )
    clusters: list[dict] = []
    for box in ordered:
        placed = False
        model = str(box["model"])
        for cluster in clusters:
            if model in cluster["models"]:
                continue
            if iou_xyxy(box["xyxy"], cluster["fused"]) >= float(iou_thr):
                cluster["members"].append(box)
                cluster["models"].add(model)
                cluster["fused"] = _weighted_xyxy(cluster["members"])
                placed = True
                break
        if not placed:
            clusters.append({
                "members": [box],
                "models": {model},
                "fused": [float(v) for v in box["xyxy"]],
            })
    fused: list[dict] = []
    for cluster in clusters:
        members = cluster["members"]
        confidence = sum(float(member["confidence"]) for member in members) / float(n_models)
        fused.append({
            "label": _vote_label(members),
            "confidence": round(confidence, 6),
            "xyxy": _weighted_xyxy(members),
            "n_models": len(cluster["models"]),
        })
    fused.sort(key=lambda box: (-float(box["confidence"]), _bdd_pos(str(box["label"])), str(box["label"])))
    return fused


def _load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def build_teacher(preds: Path, models: list[str], iou: float, out: Path) -> dict:
    preds = Path(preds)
    out = Path(out)
    refuse_overwrite(out)
    meta_path = Path(str(out) + ".meta.json")
    refuse_overwrite(meta_path)
    names = [str(name) for name in models]
    if not names:
        raise SystemExit("--models needs at least one name")
    if len(set(names)) != len(names):
        raise SystemExit("--models names must be unique")
    rows = _load_jsonl(preds)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_in = 0
    n_out = 0
    with out.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            frame_file = str(row["frame_file"])
            image_wh = row.get("image_wh")
            if not image_wh or len(image_wh) < 2:
                raise SystemExit("missing image_wh for %s" % frame_file)
            model_rows = (row.get("models") or {})
            boxes: list[dict] = []
            for name in names:
                for box in model_rows.get(name) or []:
                    xyxy = box.get("xyxy")
                    if not xyxy or len(xyxy) < 4:
                        raise SystemExit("bad xyxy for %s model %s" % (frame_file, name))
                    boxes.append({
                        "model": name,
                        "label": str(box.get("label", "")),
                        "confidence": float(box.get("confidence", 0.0)),
                        "xyxy": [float(v) for v in xyxy[:4]],
                    })
            n_in += len(boxes)
            teacher = cluster_frame(boxes, iou, len(names))
            n_out += len(teacher)
            record = {
                "frame_file": frame_file,
                "image_wh": [int(image_wh[0]), int(image_wh[1])],
                "models": {"teacher": teacher},
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    meta = {
        "inputs_sha256": {"preds": file_sha256(preds)},
        "args": {
            "preds": str(preds),
            "models": names,
            "iou": float(iou),
            "out": str(out),
        },
        "counts": {"frames": len(rows), "input_boxes": n_in, "teacher_boxes": n_out},
    }
    meta_path.write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(meta["counts"]))
    return meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Weighted-box fusion of pooled detector predictions")
    parser.add_argument("--preds", type=Path, required=True)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--iou", type=float, default=0.6)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    build_teacher(args.preds, list(args.models), args.iou, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
