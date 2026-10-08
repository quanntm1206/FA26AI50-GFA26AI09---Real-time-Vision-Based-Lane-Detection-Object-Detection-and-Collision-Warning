"""Build A73 silver detection pack from pool frames.

Usage:
  python a73_silver_pack.py --a-root A --objects objects_v2.jsonl
                             --min-conf 0.6 --guard-seconds 60
                             --out O --bdd-det-root R
"""
from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

BDD_10 = ["pedestrian", "rider", "car", "truck", "bus", "train",
          "motorcycle", "bicycle", "traffic light", "traffic sign"]


def refuse_overwrite(path: Path) -> None:
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")


def xyxy_to_yolo_line(cls_id: int, x1: float, y1: float, x2: float, y2: float,
                       img_w: int, img_h: int) -> str:
    cx = (x1 + x2) / 2 / img_w
    cy = (y1 + y2) / 2 / img_h
    bw = (x2 - x1) / img_w
    bh = (y2 - y1) / img_h
    return f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def guard_excluded_frame_files(rows: list[dict], guard_seconds: float) -> set[str]:
    """Return frame_file strings within guard_seconds of eval/embargo rows."""
    guard_ms = guard_seconds * 1000
    embargo_by_session: dict[str, list[float]] = {}
    for r in rows:
        if r.get("split") in ("eval", "embargo"):
            sess = r.get("session", "")
            vm = r.get("video_ms")
            if vm is not None:
                embargo_by_session.setdefault(sess, []).append(float(vm))
    excluded: set[str] = set()
    for r in rows:
        if r.get("split") != "pool" or r.get("source") != "A73":
            continue
        sess = r.get("session", "")
        vm = r.get("video_ms")
        if vm is None:
            excluded.add(r["frame_file"])
            continue
        vm_f = float(vm)
        if any(abs(vm_f - et) <= guard_ms for et in embargo_by_session.get(sess, [])):
            excluded.add(r["frame_file"])
    return excluded

def build_silver(
    a_root: Path,
    objects_jsonl: Path,
    out: Path,
    bdd_det_root: Path,
    min_conf: float = 0.6,
    guard_seconds: float = 60.0,
) -> dict:
    manifest_path = Path(out) / "silver_manifest.json"
    refuse_overwrite(manifest_path)
    a_root = Path(a_root); out = Path(out); bdd_det_root = Path(bdd_det_root)
    out_img_dir = out / "images" / "train"
    out_lab_dir = out / "labels" / "train"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lab_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for raw_line in Path(objects_jsonl).read_text(encoding="utf-8").splitlines():
        if raw_line.strip():
            rows.append(json.loads(raw_line))
    excluded = guard_excluded_frame_files(rows, guard_seconds)
    n_included = 0; n_excluded_guard = 0; n_skipped_split = 0
    cls_hist: Counter = Counter()
    for r in rows:
        if r.get("split") != "pool" or r.get("source") != "A73":
            n_skipped_split += 1
            continue
        ff = r["frame_file"]
        if ff in excluded:
            n_excluded_guard += 1
            continue
        src_img = a_root / ff
        if not src_img.is_file():
            continue
        boxes = r.get("boxes", [])
        iw = r.get("image_wh", [1920, 1080])[0]
        ih = r.get("image_wh", [1920, 1080])[1]
        label_lines = []
        for box in boxes:
            conf = float(box.get("confidence", 0.0))
            if conf < min_conf:
                continue
            label = box.get("label", "")
            if label not in BDD_10:
                continue
            cls_id = BDD_10.index(label)
            x1, y1, x2, y2 = box["xyxy"]
            label_lines.append(xyxy_to_yolo_line(cls_id, x1, y1, x2, y2, iw, ih))
            cls_hist[label] += 1
        dst_img = out_img_dir / Path(ff).name
        shutil.copyfile(src_img, dst_img)
        lab_path = out_lab_dir / (Path(ff).stem + ".txt")
        lab_path.write_text(chr(10).join(label_lines) + chr(10), encoding="utf-8", newline=chr(10))
        n_included += 1
    bdd_train = bdd_det_root / "images" / "train"
    bdd_val = bdd_det_root / "images" / "val"
    names_str = chr(10).join(f"  {i}: {n}" for i, n in enumerate(BDD_10))
    yaml_lines = [
        "train:",
        "  - " + bdd_train.resolve().as_posix(),
        "  - " + out_img_dir.resolve().as_posix(),
        "val: " + bdd_val.resolve().as_posix(),
        "nc: 10",
        "names:",
        names_str,
    ]
    yaml_content = chr(10).join(yaml_lines) + chr(10)
    (out / "data.yaml").write_text(yaml_content, encoding="utf-8", newline=chr(10))
    manifest = {
        "counts": {"included": n_included, "excluded_by_guard": n_excluded_guard,
                   "skipped_other_split": n_skipped_split},
        "class_histogram": dict(cls_hist),
        "min_conf": min_conf,
        "guard_seconds": guard_seconds,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + chr(10), encoding="utf-8", newline=chr(10))
    print(json.dumps(manifest, indent=1))
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build A73 silver detection pack")
    ap.add_argument("--a-root", type=Path, required=True)
    ap.add_argument("--objects", type=Path, required=True)
    ap.add_argument("--min-conf", type=float, default=0.6)
    ap.add_argument("--guard-seconds", type=float, default=60.0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bdd-det-root", type=Path, required=True)
    a = ap.parse_args(argv)
    build_silver(a.a_root, a.objects, a.out, a.bdd_det_root, a.min_conf, a.guard_seconds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
