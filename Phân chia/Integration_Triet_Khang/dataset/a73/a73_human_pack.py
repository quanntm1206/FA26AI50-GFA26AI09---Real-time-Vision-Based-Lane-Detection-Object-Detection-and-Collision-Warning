"""Human label pack and a session-disjoint 2-fold split.

Usage:
  python a73_human_pack.py --union eval_union.jsonl --review R1.json [R2.json ...]
      [--proposals proposals.jsonl --proposals-review P.json]
      --objects object_frames.jsonl --seed 17 --out-dir OUT

Reads reviews only. Does not open images. Refuses to overwrite an existing OUT.
Label files are ``labels/<frame_file with / replaced by __>.txt`` (YOLO, 6 decimals).
``frames.json``, ``folds.json`` and ``summary.json`` each carry ``inputs_sha256``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

from a73_eval_review import _merge_reviews, _object_groups, iou_xyxy, load_jsonl
from a73_review_page import BDD_10, load_objects, refuse_overwrite

_VID_RE = re.compile(r"VID_(\d+)")
_DEDUP_IOU = 0.5
_SHARE_LIMIT = 0.10


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def same_object_groups(clusters: list[dict], judgments: list, vans: list, dedup_iou: float = _DEDUP_IOU):
    """Return ``(truth_tokens, {root: [cluster indices]})`` from the same grouping as ``_dedup_objects``."""
    return _object_groups(clusters, judgments, vans, dedup_iou)


def dashcam_group_ids(numbers: list[int]) -> dict[int, str]:
    """Map each video number to ``dash:<first>-<last>``.

    Numbers are sorted. A number joins the current run when its gap to the
    previous number is <= 5; a larger gap starts a new run.
    """
    uniq = sorted({int(n) for n in numbers})
    out: dict[int, str] = {}
    if not uniq:
        return out
    run = [uniq[0]]

    def close(group: list[int]) -> None:
        gid = "dash:%d-%d" % (group[0], group[-1])
        for n in group:
            out[n] = gid

    for n in uniq[1:]:
        if n - run[-1] <= 5:
            run.append(n)
        else:
            close(run)
            run = [n]
    close(run)
    return out


def is_dashcam_frame(frame_file: str, source: str) -> bool:
    return frame_file.startswith("dashcam_frames/") or source == "dashcam"


def video_number(frame_file: str) -> int:
    match = _VID_RE.search(frame_file.split("/")[-1])
    if not match:
        raise SystemExit("dashcam frame has no video number: %s" % frame_file)
    return int(match.group(1))


def assign_folds(groups: list[dict], seed: int) -> dict[str, str]:
    """Assign each group id to fold ``A`` or ``B``.

    Sort by size descending, then id. Put the group on the fold with fewer
    frames. Share is the fraction of a fold's frames that are A73. Once both
    folds have frames, the two shares must stay within 10 percentage points.
    If the fewer-frames fold would break that limit and the other fold would
    not, use the other fold. An empty fold does not break the limit. When the
    frame counts are equal, ``random.Random(seed).random() < 0.5`` selects A.
    The generator is used only for that tie.
    """
    ordered = sorted(groups, key=lambda g: (-int(g["n_frames"]), str(g["id"])))
    rng = random.Random(seed)
    state = {fold: {"frames": 0, "a73": 0, "dash": 0} for fold in ("A", "B")}
    assigned: dict[str, str] = {}
    for group in ordered:
        n_a = state["A"]["frames"]
        n_b = state["B"]["frames"]
        if n_a < n_b:
            greedy = "A"
        elif n_b < n_a:
            greedy = "B"
        else:
            greedy = "A" if rng.random() < 0.5 else "B"
        other = "B" if greedy == "A" else "A"
        choice = other if _share_breaks(state, group, greedy) and not _share_breaks(state, group, other) else greedy
        assigned[str(group["id"])] = choice
        side = state[choice]
        side["frames"] += int(group["n_frames"])
        side["a73"] += int(group["n_a73"])
        side["dash"] += int(group["n_dash"])
    return assigned


def _share_breaks(state: dict, group: dict, fold: str) -> bool:
    a73 = {k: state[k]["a73"] for k in ("A", "B")}
    dash = {k: state[k]["dash"] for k in ("A", "B")}
    a73[fold] += int(group["n_a73"])
    dash[fold] += int(group["n_dash"])

    def share(side: str) -> float | None:
        total = a73[side] + dash[side]
        if total == 0:
            return None
        return a73[side] / total

    left, right = share("A"), share("B")
    if left is None or right is None:
        return False
    return abs(left - right) > _SHARE_LIMIT + 1e-9


def assert_no_group_leakage(records: list[dict]) -> None:
    """Raise if one group id is assigned to both folds."""
    seen: dict[str, str] = {}
    for rec in records:
        gid = str(rec["group"])
        fold = str(rec["fold"])
        prev = seen.get(gid)
        if prev is not None and prev != fold:
            raise AssertionError("group %s is in both folds" % gid)
        seen[gid] = fold


def select_group_boxes(clusters: list[dict], entry: dict, dedup_iou: float = _DEDUP_IOU) -> tuple[list[dict], int]:
    """One box per same-object group: the rep box of the highest-``max_conf`` cluster.

    Returns ``(boxes, n_groups_collapsed)`` where a collapsed group had more than one cluster.
    A van tick is labelled ``car``.
    """
    judgments = list(entry.get("boxes") or [])
    vans = list(entry.get("van") or [])
    truth, groups = same_object_groups(clusters, judgments, vans, dedup_iou)
    collapsed = 0
    chosen: list[dict] = []
    for idxs in groups.values():
        if len(idxs) > 1:
            collapsed += 1
        best = max(idxs, key=lambda i: (float(clusters[i].get("max_conf") or 0.0), -i))
        token = truth[best]
        if token is None:
            continue
        label = "car" if token == "van" else str(token)
        chosen.append({
            "xyxy": [float(v) for v in clusters[best]["rep_xyxy"]],
            "label": label,
            "max_conf": float(clusters[best].get("max_conf") or 0.0),
            "index": best,
        })
    chosen.sort(key=lambda b: b["index"])
    return chosen, collapsed


def suppress_proposal_overlaps(existing: list[dict], candidates: list[dict], iou: float = _DEDUP_IOU) -> list[dict]:
    """Keep existing boxes. Add candidates that do not overlap a kept box at ``iou``, highest conf first."""
    kept = [b["xyxy"] for b in existing]
    added: list[dict] = []
    for cand in sorted(candidates, key=lambda b: (-float(b["max_conf"]), int(b["index"]))):
        if any(iou_xyxy(cand["xyxy"], xy) >= iou for xy in kept):
            continue
        kept.append(cand["xyxy"])
        added.append(cand)
    added.sort(key=lambda b: b["index"])
    return added


def clip_xyxy(xyxy: list[float], img_w: int, img_h: int) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = (float(v) for v in xyxy)
    x1 = min(max(x1, 0.0), float(img_w))
    x2 = min(max(x2, 0.0), float(img_w))
    y1 = min(max(y1, 0.0), float(img_h))
    y2 = min(max(y2, 0.0), float(img_h))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return x1, y1, x2, y2


def yolo_line(label: str, xyxy: list[float], img_w: int, img_h: int) -> str | None:
    if label not in BDD_10:
        raise SystemExit("label %r is not in BDD_10" % label)
    if img_w <= 0 or img_h <= 0:
        return None
    x1, y1, x2, y2 = clip_xyxy(xyxy, img_w, img_h)
    bw, bh = x2 - x1, y2 - y1
    if bw <= 0 or bh <= 0:
        return None
    cls_id = BDD_10.index(label)
    cx = ((x1 + x2) / 2.0) / img_w
    cy = ((y1 + y2) / 2.0) / img_h
    return "%d %.6f %.6f %.6f %.6f" % (cls_id, cx, cy, bw / img_w, bh / img_h)


def label_filename(frame_file: str) -> str:
    return frame_file.replace("/", "__") + ".txt"


def _tally(counter: Counter, clusters: list[dict], entry: dict) -> None:
    judgments = list(entry.get("boxes") or [])
    for i in range(len(clusters)):
        verdict = judgments[i] if i < len(judgments) else "correct"
        if isinstance(verdict, str) and verdict.startswith("wrong_class:"):
            counter["wrong_class"] += 1
        else:
            counter[str(verdict)] += 1


def _image_wh(row: dict, frame_file: str) -> list[int]:
    wh = row.get("image_wh")
    if not wh or len(wh) < 2:
        raise SystemExit("missing image_wh for %s" % frame_file)
    return [int(wh[0]), int(wh[1])]


def _dump(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def build_human_pack(
    *,
    union_path: Path,
    review_paths: list[Path],
    objects_path: Path,
    out_dir: Path,
    seed: int = 17,
    proposals_path: Path | None = None,
    proposals_review_path: Path | None = None,
) -> dict:
    out_dir = Path(out_dir)
    refuse_overwrite(out_dir)
    if (proposals_path is None) != (proposals_review_path is None):
        raise SystemExit("pass both --proposals and --proposals-review, or neither")

    union_rows = load_jsonl(union_path)
    reviews = _merge_reviews([Path(p) for p in review_paths])
    obj_by = {r["frame_file"]: r for r in load_objects(objects_path)}
    order: list[str] = []
    union_by: dict[str, dict] = {}
    for row in union_rows:
        ff = str(row["frame_file"])
        if ff not in union_by:
            order.append(ff)
            union_by[ff] = row

    missing = [ff for ff in order if not (reviews.get(ff) or {}).get("done")]
    if missing:
        print("missing done review:", file=sys.stderr)
        for ff in missing:
            print(ff, file=sys.stderr)
        raise SystemExit(2)

    prop_by: dict[str, dict] = {}
    prop_reviews: dict[str, dict] = {}
    if proposals_path is not None and proposals_review_path is not None:
        for row in load_jsonl(proposals_path):
            prop_by[str(row["frame_file"])] = row
        prop_reviews = _merge_reviews([Path(proposals_review_path)])

    inputs_sha256 = {
        "union": file_sha256(union_path),
        "review": [file_sha256(p) for p in review_paths],
        "objects": file_sha256(objects_path),
        "proposals": file_sha256(proposals_path) if proposals_path is not None else None,
        "proposals_review": file_sha256(proposals_review_path) if proposals_review_path is not None else None,
    }

    verdicts: Counter[str] = Counter()
    collapsed = 0
    proposals_added = 0
    drawn_added = 0
    per_frame: dict[str, dict] = {}
    for ff in order:
        row = union_by[ff]
        entry = reviews[ff]
        clusters = list(row.get("clusters") or [])
        _tally(verdicts, clusters, entry)
        boxes, n_collapsed = select_group_boxes(clusters, entry)
        collapsed += n_collapsed
        wh = _image_wh(row, ff)
        obj = obj_by.get(ff) or {}
        source = str(obj.get("source") or "")
        if not source:
            source = "dashcam" if ff.startswith("dashcam_frames/") else "A73"
        missed = int(entry.get("missed_n") or 0)
        prop_entry = prop_reviews.get(ff)
        if prop_entry is not None:
            missed = int(prop_entry.get("missed_n") or 0)
            p_clusters = list((prop_by.get(ff) or {}).get("clusters") or [])
            _tally(verdicts, p_clusters, prop_entry)
            p_boxes, p_collapsed = select_group_boxes(p_clusters, prop_entry)
            collapsed += p_collapsed
            added = suppress_proposal_overlaps(boxes, p_boxes)
            proposals_added += len(added)
            boxes = boxes + added
            # boxes the reviewer drew by hand on the proposals page (a73_review_draw.py): human boxes, van tick -> car;
            # a drawn box overlapping an already kept box (IoU 0.5) is the same object and is not added twice
            drawn = [
                {"xyxy": [float(v) for v in d["xyxy"]], "label": "car" if d.get("van") else str(d["label"]),
                 "max_conf": 1.0, "index": 100000 + k}
                for k, d in enumerate(prop_entry.get("drawn") or [])
            ]
            d_added = suppress_proposal_overlaps(boxes, drawn)
            drawn_added += len(d_added)
            boxes = boxes + d_added
        per_frame[ff] = {
            "source": source,
            "image_wh": wh,
            "missed_remaining": missed,
            "boxes": boxes,
            "dashcam": is_dashcam_frame(ff, source),
        }

    numbers = [video_number(ff) for ff, rec in per_frame.items() if rec["dashcam"]]
    by_number = dashcam_group_ids(numbers)
    group_stats: dict[str, dict] = {}
    group_of: dict[str, str] = {}
    for ff, rec in per_frame.items():
        if rec["dashcam"]:
            gid = by_number[video_number(ff)]
        else:
            gid = ff.split("/")[0]
        group_of[ff] = gid
        st = group_stats.setdefault(gid, {"id": gid, "n_frames": 0, "n_a73": 0, "n_dash": 0})
        st["n_frames"] += 1
        if rec["dashcam"]:
            st["n_dash"] += 1
        else:
            st["n_a73"] += 1

    fold_of = assign_folds(list(group_stats.values()), seed)
    frame_rows = [{"frame_file": ff, "group": group_of[ff], "fold": fold_of[group_of[ff]]} for ff in order]
    assert_no_group_leakage(frame_rows)

    out_dir.mkdir(parents=True)
    label_dir = out_dir / "labels"
    label_dir.mkdir()

    frames_out: dict[str, dict] = {}
    hist: dict[str, Counter] = {"A": Counter(), "B": Counter()}
    frame_counts = {"A": 0, "B": 0}
    a73_counts = {"A": 0, "B": 0}
    dash_counts = {"A": 0, "B": 0}
    n_boxes = 0
    for ff in order:
        rec = per_frame[ff]
        fold = fold_of[group_of[ff]]
        wh = rec["image_wh"]
        lines: list[str] = []
        for box in rec["boxes"]:
            line = yolo_line(box["label"], box["xyxy"], wh[0], wh[1])
            if line is None:
                continue
            lines.append(line)
            hist[fold][box["label"]] += 1
        text = "" if not lines else "\n".join(lines) + "\n"
        (label_dir / label_filename(ff)).write_text(text, encoding="utf-8", newline="\n")
        n_boxes += len(lines)
        frame_counts[fold] += 1
        if rec["dashcam"]:
            dash_counts[fold] += 1
        else:
            a73_counts[fold] += 1
        frames_out[ff] = {
            "fold": fold,
            "group": group_of[ff],
            "source": rec["source"],
            "n_boxes": len(lines),
            "missed_remaining": rec["missed_remaining"],
            "image_wh": wh,
        }

    fold_groups = {"A": [], "B": []}
    for gid, fold in fold_of.items():
        fold_groups[fold].append(gid)
    for fold in ("A", "B"):
        fold_groups[fold].sort()

    frames_doc = {"inputs_sha256": inputs_sha256, "frames": frames_out}
    folds_doc = {
        "A": fold_groups["A"],
        "B": fold_groups["B"],
        "frame_counts": frame_counts,
        "a73_counts": a73_counts,
        "dashcam_counts": dash_counts,
        "class_histogram": {
            fold: {k: hist[fold][k] for k in sorted(hist[fold])}
            for fold in ("A", "B")
        },
        "inputs_sha256": inputs_sha256,
    }
    summary = {
        "totals": {
            "frames": len(order),
            "boxes": n_boxes,
            "groups": len(group_stats),
        },
        "verdict_counts": {k: verdicts[k] for k in sorted(verdicts)},
        "dedup_groups_collapsed": collapsed,
        "proposals_added": proposals_added,
        "drawn_added": drawn_added,
        "inputs_sha256": inputs_sha256,
    }
    _dump(out_dir / "frames.json", frames_doc)
    _dump(out_dir / "folds.json", folds_doc)
    _dump(out_dir / "summary.json", summary)
    print(json.dumps({"wrote": str(out_dir), "frames": len(order), "boxes": n_boxes}))
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build a human YOLO label pack and a 2-fold session split")
    ap.add_argument("--union", type=Path, required=True)
    ap.add_argument("--review", type=Path, nargs="+", required=True)
    ap.add_argument("--proposals", type=Path, default=None)
    ap.add_argument("--proposals-review", type=Path, default=None)
    ap.add_argument("--objects", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)
    build_human_pack(
        union_path=args.union,
        review_paths=list(args.review),
        objects_path=args.objects,
        out_dir=args.out_dir,
        seed=args.seed,
        proposals_path=args.proposals,
        proposals_review_path=args.proposals_review,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
