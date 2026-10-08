"""A73 pool prelabel review: stratified HTML cards + merge summary.

Usage:
  python a73_review_page.py --a-root A --objects objects_v2.jsonl --split pool --n 100 --seed 17 --out review.html
  python a73_review_page.py merge --objects objects_v2.jsonl --review a73_pool_review.json --out summary.json
"""
from __future__ import annotations

import argparse
import base64
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

BDD_10 = [
    "pedestrian", "rider", "car", "truck", "bus", "train",
    "motorcycle", "bicycle", "traffic light", "traffic sign",
]


def refuse_overwrite(path: Path) -> None:
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")


def load_objects(path: Path) -> list[dict]:
    rows: list[dict] = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def sample_pool_frames(rows: list[dict], n: int, seed: int, split: str = "pool") -> list[dict]:
    """Deterministic stratified sample of A73 rows with split==pool by (session, lighting)."""
    cands = [
        r for r in rows
        if r.get("split") == split and r.get("source") == "A73"
    ]
    if n <= 0 or not cands:
        return []
    by_key: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in cands:
        key = (str(r.get("session") or ""), str(r.get("lighting") or ""))
        by_key[key].append(r)
    rng = random.Random(seed)
    groups: list[list[dict]] = []
    for key in sorted(by_key):
        g = list(by_key[key])
        g.sort(key=lambda r: r["frame_file"])
        rng.shuffle(g)
        groups.append(g)
    out: list[dict] = []
    ptrs = [0] * len(groups)
    while len(out) < min(n, len(cands)):
        progressed = False
        for gi, g in enumerate(groups):
            if ptrs[gi] < len(g):
                out.append(g[ptrs[gi]])
                ptrs[gi] += 1
                progressed = True
                if len(out) >= n:
                    break
        if not progressed:
            break
    return out


def _draw_review_jpeg(img_path: Path, boxes: list[dict]) -> bytes:
    """Draw numbered boxes (label + conf) on the image; return JPEG bytes."""
    import cv2
    import numpy as np

    raw = np.fromfile(str(img_path), dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size else None
    if img is None:
        raise SystemExit(f"unreadable image: {img_path}")
    for i, b in enumerate(boxes):
        xyxy = b.get("xyxy") or b.get("bbox_xyxy_px")
        if not xyxy or len(xyxy) != 4:
            continue
        x1, y1, x2, y2 = (int(round(float(v))) for v in xyxy)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = str(b.get("label") or "")
        conf = b.get("confidence", b.get("conf"))
        conf_s = f"{float(conf):.2f}" if conf is not None else "?"
        text = f"{i}:{label} {conf_s}"
        cv2.putText(
            img, text, (x1, max(12, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA,
        )
    ok, buf = cv2.imencode(".jpg", img)
    if not ok:
        raise SystemExit(f"jpeg encode failed for {img_path}")
    return buf.tobytes()


def _box_options(pred_label: str) -> str:
    q = chr(34)
    opts = ["<option value=" + q + "correct" + q + " selected>correct</option>"]
    for c in BDD_10:
        opts.append("<option value=" + q + "wrong_class:" + c + q + ">wrong_class:" + c + "</option>")
    opts.append("<option value=" + q + "false_positive" + q + ">false_positive</option>")
    _ = pred_label
    return "".join(opts)


def cmd_html(*, a_root: Path, objects_path: Path, split: str, n: int, seed: int, out: Path) -> int:
    refuse_overwrite(out)
    a_root = Path(a_root)
    rows = load_objects(objects_path)
    sample = sample_pool_frames(rows, n, seed, split=split)
    q = chr(34)
    cards = []
    for rec in sample:
        ff = rec["frame_file"]
        boxes = list(rec.get("boxes") or [])
        jpg = _draw_review_jpeg(a_root / ff, boxes)
        b64 = base64.b64encode(jpg).decode("ascii")
        box_html = []
        for i, b in enumerate(boxes):
            lab = str(b.get("label") or "")
            conf = b.get("confidence", b.get("conf"))
            conf_s = f"{float(conf):.2f}" if conf is not None else "?"
            box_html.append(
                "<label class=" + q + "box" + q + ">#" + str(i) + " " + lab + " (" + conf_s + ") "
                + "<select data-box=" + q + str(i) + q + ">" + _box_options(lab) + "</select></label>"
            )
        sess = str(rec.get("session") or "")
        light = str(rec.get("lighting") or "")
        cards.append(
            "<div class=" + q + "card" + q + " data-frame=" + q + ff + q + ">"
            + "<img src=" + q + "data:image/jpeg;base64," + b64 + q + " alt=" + q + ff + q + "/>"
            + "<div class=" + q + "meta" + q + "><b>" + ff + "</b><br/>session=" + sess
            + " lighting=" + light + " boxes=" + str(len(boxes)) + "</div>"
            + "<div class=" + q + "boxes" + q + ">" + "".join(box_html) + "</div>"
            + "<label><input type=" + q + "checkbox" + q + " class=" + q + "missed" + q + "/> missed objects</label>"
            + "<label>note <input type=" + q + "text" + q + " class=" + q + "note" + q
            + " style=" + q + "width:100%" + q + "/></label>"
            + "</div>"
        )
    joined = "".join(cards)
    bar = (
        "<div id=" + q + "bar" + q + "><strong>A73 pool review</strong> (seed="
        + str(seed) + ", n=" + str(len(sample)) + ", split=" + split + ")"
        + "<button type=" + q + "button" + q + " id=" + q + "export" + q + ">Export JSON</button></div>"
    )
    script = (
        "const SEED = " + str(seed) + ";\n"
        + "document.getElementById(" + q + "export" + q + ").onclick = function () {\n"
        + "  const items = {};\n"
        + "  document.querySelectorAll(" + q + ".card" + q + ").forEach(function (card) {\n"
        + "    const ff = card.getAttribute(" + q + "data-frame" + q + ");\n"
        + "    const boxes = [];\n"
        + "    card.querySelectorAll(" + q + "select[data-box]" + q + ").forEach(function (sel) {\n"
        + "      boxes.push(sel.value);\n"
        + "    });\n"
        + "    items[ff] = {\n"
        + "      boxes: boxes,\n"
        + "      missed: card.querySelector(" + q + ".missed" + q + ").checked,\n"
        + "      note: card.querySelector(" + q + ".note" + q + ").value || " + q + q + "\n"
        + "    };\n"
        + "  });\n"
        + "  const payload = {schema: " + q + "a73-pool-review-v1" + q + ", seed: SEED, items: items};\n"
        + "  const blob = new Blob([JSON.stringify(payload, null, 1)], {type: " + q + "application/json" + q + "});\n"
        + "  const a = document.createElement(" + q + "a" + q + ");\n"
        + "  a.href = URL.createObjectURL(blob);\n"
        + "  a.download = " + q + "a73_pool_review.json" + q + ";\n"
        + "  a.click();\n"
        + "  URL.revokeObjectURL(a.href);\n"
        + "};\n"
    )
    style = (
        "body{font-family:system-ui,sans-serif;margin:1rem;background:#111;color:#eee}"
        ".grid{display:flex;flex-wrap:wrap;gap:1rem}"
        ".card{width:420px;background:#1c1c1c;padding:.6rem;border-radius:6px}"
        ".card img{width:100%;height:auto;display:block;background:#000}"
        ".meta{font-size:.85rem;margin:.4rem 0}"
        ".box{display:block;font-size:.8rem;margin:.2rem 0}"
        "select{max-width:100%}"
        "#bar{position:sticky;top:0;background:#222;padding:.6rem 1rem;margin:-1rem -1rem 1rem;"
        "display:flex;gap:1rem;align-items:center}"
        "button{padding:.4rem .8rem;cursor:pointer}"
    )
    html = (
        "<!DOCTYPE html>\n"
        + "<html lang=" + q + "en" + q + "><head><meta charset=" + q + "utf-8" + q + "/><title>A73 pool review</title>\n"
        + "<style>" + style + "</style></head><body>\n"
        + bar + "\n"
        + "<div class=" + q + "grid" + q + ">" + joined + "</div>\n"
        + "<script>\n" + script + "</script>\n"
        + "</body></html>\n"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8", newline="\n")
    print(json.dumps({"wrote": str(out), "n": len(sample), "seed": seed}))
    return 0


def merge_review(objects_path: Path, review_path: Path) -> dict:
    """Compute precision per class, wrong-class confusion, images with misses."""
    by_ff = {r["frame_file"]: r for r in load_objects(objects_path)}
    rev = json.loads(Path(review_path).read_text(encoding="utf-8"))
    items = rev.get("items") or {}
    correct_by: Counter[str] = Counter()
    total_by: Counter[str] = Counter()
    confusion: Counter[str] = Counter()
    images_with_misses: list[str] = []
    for ff, entry in sorted(items.items()):
        rec = by_ff.get(ff) or {}
        pred_boxes = list(rec.get("boxes") or [])
        judgments = list(entry.get("boxes") or [])
        if entry.get("missed"):
            images_with_misses.append(ff)
        for i, judgment in enumerate(judgments):
            pred = str((pred_boxes[i] if i < len(pred_boxes) else {}).get("label") or "")
            if not pred:
                continue
            total_by[pred] += 1
            if judgment == "correct":
                correct_by[pred] += 1
            elif isinstance(judgment, str) and judgment.startswith("wrong_class:"):
                true_c = judgment.split(":", 1)[1]
                confusion[f"{pred}->{true_c}"] += 1
    precision = {
        cls: (correct_by[cls] / total_by[cls] if total_by[cls] else None)
        for cls in sorted(total_by)
    }
    return {
        "schema": "a73-pool-review-summary-v1",
        "seed": rev.get("seed"),
        "n_images": len(items),
        "precision_per_class": precision,
        "wrong_class_confusion": dict(sorted(confusion.items())),
        "images_with_misses": images_with_misses,
    }


def cmd_merge(*, objects_path: Path, review_path: Path, out: Path) -> int:
    refuse_overwrite(out)
    result = merge_review(objects_path, review_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result, indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "merge":
        ap = argparse.ArgumentParser(description="Merge A73 pool human review into summary JSON")
        ap.add_argument("merge_cmd", nargs="?", default="merge")
        ap.add_argument("--objects", type=Path, required=True)
        ap.add_argument("--review", type=Path, required=True)
        ap.add_argument("--out", type=Path, required=True)
        a = ap.parse_args(argv)
        return cmd_merge(objects_path=a.objects, review_path=a.review, out=a.out)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a-root", type=Path, required=True)
    ap.add_argument("--objects", type=Path, required=True)
    ap.add_argument("--split", default="pool")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    return cmd_html(
        a_root=a.a_root, objects_path=a.objects, split=a.split, n=a.n, seed=a.seed, out=a.out,
    )


if __name__ == "__main__":
    raise SystemExit(main())
