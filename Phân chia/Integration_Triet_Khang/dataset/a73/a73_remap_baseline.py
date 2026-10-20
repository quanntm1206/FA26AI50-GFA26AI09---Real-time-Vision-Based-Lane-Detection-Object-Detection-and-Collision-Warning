"""Offline VN remap baseline on the pooled human review.

  python a73_remap_baseline.py --union eval_union.jsonl --reviews R.json --out remap_baseline_v1.json

Applies ``vn_class_remap`` to each model's own member boxes and rescores with
``a73_eval_review`` (no copied match rules). Only frames whose review item is done are used.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(PKG / "runtime") not in sys.path:
    sys.path.insert(0, str(PKG / "runtime"))

import a73_eval_review as ER  # noqa: E402
from vn_class_remap import vn_class_remap  # noqa: E402

VRU = {"pedestrian", "rider", "bicycle", "motorcycle"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(Path(path).read_bytes())
    return h.hexdigest()


def _done_frames(union_rows: list[dict], reviews: dict) -> list[tuple[dict, dict]]:
    out = []
    for row in union_rows:
        entry = reviews.get(row["frame_file"])
        if entry and entry.get("done"):
            out.append((row, entry))
    return out


def _models(rows: list[tuple[dict, dict]]) -> list[str]:
    names: set[str] = set()
    for row, _entry in rows:
        for cl in row.get("clusters") or []:
            names.update((cl.get("members") or {}).keys())
    return sorted(names)


def _metrics(rows: list[tuple[dict, dict]], model: str, dedup_iou: float, *, agnostic: bool) -> dict:
    tp = n = 0
    vtp = vn = 0
    objects = 0
    for row, entry in rows:
        clusters = list(row.get("clusters") or [])
        judgments = list(entry.get("boxes") or [])
        vans = list(entry.get("van") or [])
        demoted, n_obj = ER._dedup_objects(clusters, judgments, vans, dedup_iou)
        objects += n_obj
        for i, cl in enumerate(clusters):
            if model not in (cl.get("members") or {}):
                continue
            verdict = str(judgments[i]) if i < len(judgments) else "correct"
            is_obj, true_class = ER._truth_from_verdict(verdict, str(cl.get("label") or ""))
            is_van = bool(vans[i]) if i < len(vans) else False
            member = cl["members"][model]
            n += 1
            ok = bool(
                is_obj
                and (i, model) not in demoted
                and (True if agnostic else ER._member_is_tp(str(member.get("label") or ""), true_class, is_van))
            )
            tp += int(ok)
            if str(member.get("label") or "") in VRU:
                vn += 1
                vtp += int(ok)
    return {
        "precision": (tp / n) if n else None,
        "recall_pool": (tp / objects) if objects else None,
        "vru_precision": (vtp / vn) if vn else None,
    }


def _vru_recall(rows: list[tuple[dict, dict]], model: str, dedup_iou: float) -> float | None:
    """Distinct VRU objects (dedup groups) hit by a class-correct, non-demoted member."""
    hits = 0
    total = 0
    for row, entry in rows:
        clusters = list(row.get("clusters") or [])
        judgments = list(entry.get("boxes") or [])
        vans = list(entry.get("van") or [])
        demoted, _n_obj = ER._dedup_objects(clusters, judgments, vans, dedup_iou)
        _truth, groups = ER._object_groups(clusters, judgments, vans, dedup_iou)
        group_of: dict[int, int] = {}
        for gid, idxs in groups.items():
            for i in idxs:
                group_of[i] = gid
        found: dict[int, bool] = {}
        for i, cl in enumerate(clusters):
            verdict = str(judgments[i]) if i < len(judgments) else "correct"
            is_obj, true_class = ER._truth_from_verdict(verdict, str(cl.get("label") or ""))
            is_van = bool(vans[i]) if i < len(vans) else False
            if not is_obj or true_class not in VRU:
                continue
            key = group_of.get(i, i)
            member = (cl.get("members") or {}).get(model)
            ok = bool(
                member is not None
                and (i, model) not in demoted
                and ER._member_is_tp(str(member.get("label") or ""), true_class, is_van)
            )
            found[key] = found.get(key, False) or ok
        total += len(found)
        hits += sum(1 for ok in found.values() if ok)
    return (hits / total) if total else None


def _remap_members(union_rows: list[dict]) -> tuple[list[dict], dict]:
    """Copy the union and rewrite each model's member labels via ``vn_class_remap``."""
    rows = copy.deepcopy(union_rows)
    counts: dict[str, dict] = {}
    for row in rows:
        per_model: dict[str, list[dict]] = {}
        for cl in row.get("clusters") or []:
            for model, member in (cl.get("members") or {}).items():
                per_model.setdefault(model, []).append(member)
        for model, boxes in per_model.items():
            remapped, stats = vn_class_remap(boxes)
            bucket = counts.setdefault(model, {"pedestrian_to_rider": 0, "bicycle_to_motorcycle": 0})
            bucket["pedestrian_to_rider"] += int(stats["pedestrian_to_rider"])
            bucket["bicycle_to_motorcycle"] += int(stats["bicycle_to_motorcycle"])
            for src, dst in zip(boxes, remapped):
                src["label"] = dst["label"]
                if "remapped_from" in dst:
                    src["remapped_from"] = dst["remapped_from"]
    return rows, counts


def _pack(metrics: dict, vru_recall: float | None, agnostic: float | None) -> dict:
    return {
        "precision": metrics["precision"],
        "recall_pool": metrics["recall_pool"],
        "vru_precision": metrics["vru_precision"],
        "vru_recall_pool_only": vru_recall,
        "class_agnostic_precision": agnostic,
    }


def build_baseline(union_rows: list[dict], reviews: dict, dedup_iou: float) -> dict:
    done = _done_frames(union_rows, reviews)
    remapped_rows, counts = _remap_members(union_rows)
    done_rm = _done_frames(remapped_rows, reviews)
    models = {}
    for model in _models(done):
        as_is = _metrics(done, model, dedup_iou, agnostic=False)
        as_is_agn = _metrics(done, model, dedup_iou, agnostic=True)
        after = _metrics(done_rm, model, dedup_iou, agnostic=False)
        after_agn = _metrics(done_rm, model, dedup_iou, agnostic=True)
        models[model] = {
            "as_is": _pack(as_is, _vru_recall(done, model, dedup_iou), as_is_agn["precision"]),
            "remap": _pack(after, _vru_recall(done_rm, model, dedup_iou), after_agn["precision"]),
        }
    return {"models": models, "remapped_counts": counts}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--union", type=Path, required=True)
    ap.add_argument("--reviews", type=Path, nargs="+", required=True)
    ap.add_argument("--dedup-iou", type=float, default=0.5)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    ER.refuse_overwrite(args.out)
    union_rows = ER.load_jsonl(args.union)
    reviews = ER._merge_reviews(list(args.reviews))
    body = build_baseline(union_rows, reviews, args.dedup_iou)
    doc = {
        "schema": "remap-baseline-v1",
        "dedup_iou": args.dedup_iou,
        "input_sha256": {
            "union": _sha256(args.union),
            "reviews": [{"path": str(p), "sha256": _sha256(p)} for p in args.reviews],
        },
        "remapped_counts": body["remapped_counts"],
        "models": body["models"],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    partial = Path(str(args.out) + ".partial")
    partial.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    partial.replace(args.out)
    print(json.dumps({"wrote": str(args.out), "models": sorted(doc["models"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
