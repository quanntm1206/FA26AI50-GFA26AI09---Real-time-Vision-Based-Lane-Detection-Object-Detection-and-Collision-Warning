"""Task V5: A73 pool review page v2 (SVG overlay, queue lighting, autosave)."""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

PKG = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PKG / "dataset" / "a73")]

import a73_review_page as RP  # noqa: E402


def _write_jpg(path: Path, h: int = 1080, w: int = 1920) -> None:
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = (40, 80, 120)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    assert ok
    path.write_bytes(buf.tobytes())


def _queue_csv(path: Path, rows: list[dict]) -> None:
    fields = ["split", "block_id", "lighting", "source", "session", "frame_file", "video_ms"]
    with path.open("w", encoding="utf-8-sig", newline=chr(10)) as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            base = {k: "" for k in fields}
            base.update(r)
            w.writerow(base)


def _objects_no_lighting(n: int = 3) -> list[dict]:
    """objects_v2-style rows without lighting (lighting comes from --queue)."""
    rows = []
    for i in range(n):
        ff = f"sess/frame_{i:02d}.jpg"
        rows.append({
            "frame_file": ff, "split": "pool", "source": "A73", "session": "sess",
            "boxes": [
                {"label": "car", "confidence": 0.9, "xyxy": [10, 20, 200, 300]},
                {"label": "traffic sign", "confidence": 0.8, "xyxy": [400, 50, 500, 150]},
            ],
        })
    rows.append({
        "frame_file": "other.jpg", "split": "eval", "source": "A73", "session": "sess",
        "boxes": [],
    })
    return rows


def test_v2_sample_same_seed_unchanged():
    rows = []
    for sess in ("S1", "S2"):
        for light in ("day", "night"):
            for i in range(3):
                rows.append({
                    "frame_file": f"{sess}/{light}_{i}.jpg", "split": "pool", "source": "A73",
                    "session": sess, "lighting": light, "boxes": [],
                })
    a = RP.sample_pool_frames(rows, 8, 17)
    b = RP.sample_pool_frames(rows, 8, 17)
    assert a == b and len(a) == 8


def test_v2_svg_rect_and_label_per_box_and_queue_lighting(tmp_path):
    a_root = tmp_path / "A"
    rows = _objects_no_lighting(3)
    pool = [r for r in rows if r["split"] == "pool"]
    for r in pool:
        _write_jpg(a_root / r["frame_file"])
    objs = tmp_path / "objects_v2.jsonl"
    objs.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8", newline="\n")
    q = tmp_path / "eval_split.csv"
    _queue_csv(q, [
        {"split": "pool", "lighting": "dusk", "source": "A73", "session": "sess",
         "frame_file": r["frame_file"], "video_ms": "1000"}
        for r in pool
    ])
    out = tmp_path / "review.html"
    assert RP.main([
        "--a-root", str(a_root), "--objects", str(objs), "--queue", str(q),
        "--split", "pool", "--n", "3", "--seed", "17", "--out", str(out),
    ]) == 0
    html = out.read_text(encoding="utf-8")
    assert html.count('class="card"') == 3 or html.count("class=" + chr(34) + "card" + chr(34)) == 3
    # SVG: one rect.obox + one label group per box; labels include #k
    assert html.count('class="obox"') == 6 or html.count("class=" + chr(34) + "obox" + chr(34)) == 6
    assert html.count('class="olabel"') == 6 or html.count("class=" + chr(34) + "olabel" + chr(34)) == 6
    assert "#0 car" in html and "#1 traffic sign" in html
    assert "font-size=" + chr(34) + "22" + chr(34) in html or "font-size=\"22\"" in html or 'font-size="22"' in html
    assert "lighting=dusk" in html
    assert "lighting=" + chr(34) not in html  # not an attribute form check; meta text
    assert "session=sess" in html
    assert "viewBox=" in html or "viewBox=" + chr(34) in html
    assert "1920" in html and "1080" in html
    # instructions + sticky done bar
    assert "traffic sign" in html
    assert "done 0 / 3" in html or "done-count" in html
    assert "Reset all" in html
    assert "localStorage" in html
    assert "try {" in html and "catch" in html
    assert "a73-pool-review-v1" in html
    assert "done:" in html  # export field


def test_v2_page_size_resized_small(tmp_path):
    a_root = tmp_path / "A"
    rows = _objects_no_lighting(3)
    pool = [r for r in rows if r["split"] == "pool"]
    for r in pool:
        _write_jpg(a_root / r["frame_file"], h=1080, w=1920)
    objs = tmp_path / "objects_v2.jsonl"
    objs.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8", newline="\n")
    q = tmp_path / "eval_split.csv"
    _queue_csv(q, [
        {"split": "pool", "lighting": "day", "source": "A73", "session": "sess",
         "frame_file": r["frame_file"], "video_ms": "1"}
        for r in pool
    ])
    out = tmp_path / "review.html"
    assert RP.main([
        "--a-root", str(a_root), "--objects", str(objs), "--queue", str(q),
        "--n", "3", "--seed", "17", "--out", str(out),
    ]) == 0
    html_size = out.stat().st_size
    # 3 full 1920x1080 JPEGs at q95 are >> 3 * ~150KB; resized 1280-wide page must stay modest
    raw_total = sum((a_root / r["frame_file"]).stat().st_size for r in pool)
    assert html_size < raw_total, (html_size, raw_total)
    assert html_size < 2_500_000


def test_v2_export_schema_and_merge_with_done(tmp_path):
    rows = [
        {"frame_file": "a.jpg", "split": "pool", "source": "A73", "session": "S",
         "boxes": [
             {"label": "car", "confidence": 0.9, "xyxy": [0, 0, 1, 1]},
             {"label": "bicycle", "confidence": 0.8, "xyxy": [0, 0, 1, 1]},
         ]},
        {"frame_file": "b.jpg", "split": "pool", "source": "A73", "session": "S",
         "boxes": [{"label": "pedestrian", "confidence": 0.9, "xyxy": [0, 0, 1, 1]}]},
    ]
    objs = tmp_path / "o.jsonl"
    objs.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8", newline="\n")
    review = {
        "schema": "a73-pool-review-v1", "seed": 17,
        "items": {
            "a.jpg": {"boxes": ["correct", "false_positive"], "missed": False, "note": "", "done": True},
            "b.jpg": {"boxes": ["correct"], "missed": True, "note": "x", "done": False},
        },
    }
    rev = tmp_path / "a73_pool_review.json"
    rev.write_text(json.dumps(review), encoding="utf-8")
    out = tmp_path / "summary.json"
    assert RP.main(["merge", "--objects", str(objs), "--review", str(rev), "--out", str(out)]) == 0
    s = json.loads(out.read_text(encoding="utf-8"))
    assert s["schema"] == "a73-pool-review-summary-v1"
    assert s["precision_per_class"]["car"] == pytest.approx(1.0)
    assert s["precision_per_class"]["bicycle"] == pytest.approx(0.0)
    assert s["images_with_misses"] == ["b.jpg"]



def test_v5b_layout_sticky_and_labels(tmp_path):
    """V5b: side-by-side sticky image, labels, swatch, no overflow."""
    a_root = tmp_path / "A"
    rows = _objects_no_lighting(2)
    pool = [r for r in rows if r["split"] == "pool"]
    for r in pool:
        _write_jpg(a_root / r["frame_file"])
    objs = tmp_path / "objects_v2.jsonl"
    nl = chr(10)
    objs.write_text(nl.join(json.dumps(r) for r in rows) + nl, encoding="utf-8", newline=nl)
    q = tmp_path / "eval_split.csv"
    _queue_csv(q, [
        {"split": "pool", "lighting": "day", "source": "A73", "session": "sess",
         "frame_file": r["frame_file"], "video_ms": "1"}
        for r in pool
    ])
    out = tmp_path / "review.html"
    assert RP.main([
        "--a-root", str(a_root), "--objects", str(objs), "--queue", str(q),
        "--n", "2", "--seed", "17", "--out", str(out),
    ]) == 0
    html = out.read_text(encoding="utf-8")
    assert "grid-template-columns:68% 32%" in html
    assert "card-media" in html and "card-side" in html
    assert "position:sticky" in html
    assert "--bar-h" in html and "+ 8px" in html
    assert "@media (max-width:999px)" in html
    assert "max-height:45vh" in html
    assert "object-fit:contain" in html
    assert "box-sizing:border-box" in html
    assert "max-width:100%" in html
    assert "flex-wrap:wrap" in html
    assert "Có đối tượng bị sót" in html
    assert "Ghi chú" in html
    assert "missed objectsnote" not in html
    assert "/> missed objects" not in html
    assert "font-size:13px" in html
    assert "swatch" in html
    assert "#e6194b" in html
    assert "a73-pool-review-v1" in html
    assert "localStorage" in html

def test_v2_encode_width_1280(tmp_path):
    import cv2
    img_path = tmp_path / "big.jpg"
    _write_jpg(img_path, 1080, 1920)
    data, ow, oh = RP._encode_review_jpeg(img_path)
    assert (ow, oh) == (1920, 1080)
    arr = np.frombuffer(data, dtype=np.uint8)
    dec = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    assert dec is not None and dec.shape[1] == 1280
