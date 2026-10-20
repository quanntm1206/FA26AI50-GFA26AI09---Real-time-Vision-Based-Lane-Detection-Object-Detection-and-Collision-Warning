"""Task T1b: low-confidence proposals for frames with missed objects."""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PKG / "dataset" / "a73")]

import a73_eval_predict as EP  # noqa: E402
import a73_eval_review as ER  # noqa: E402


def _write_jpg(path: Path, h: int = 120, w: int = 160) -> None:
    import cv2
    import numpy as np
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = (30, 60, 90)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    assert ok
    path.write_bytes(buf.tobytes())


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()


def _jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
        newline="\n",
    )


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _cl(xy: list, label: str) -> dict:
    return {
        "rep_xyxy": list(xy),
        "label": label,
        "max_conf": 0.9,
        "members": {"v1": {"label": label, "confidence": 0.9, "xyxy": list(xy)}},
    }


class _T:
    def __init__(self, v):
        self._v = v

    def tolist(self):
        return self._v


class _FakeBoxes:
    def __init__(self):
        self.xyxy = _T([[1.0, 2.0, 10.0, 12.0]])
        self.conf = _T([0.4])
        self.cls = _T([2])

    def __len__(self):
        return 1


class _FakeRes:
    names = {2: "car"}
    boxes = _FakeBoxes()


def _result_and_weights(tmp_path: Path) -> tuple[Path, Path]:
    weights = tmp_path / "w.pt"
    weights.write_bytes(b"fake-weights-bytes")
    result = tmp_path / "result.json"
    result.write_text(json.dumps({
        "model": "toy",
        "best_pt": {"path": str(weights), "sha256": _sha_file(weights)},
    }), encoding="utf-8")
    return result, weights


def test_predict_frames_list_order_unknown_and_augment(tmp_path, monkeypatch, capsys):
    a_root = tmp_path / "A"
    names = ["a.jpg", "b.jpg", "c.jpg", "d.jpg"]
    for name in names:
        _write_jpg(a_root / name, h=40, w=50)
    objs = tmp_path / "objects.jsonl"
    _jsonl(objs, [
        {"frame_file": "a.jpg", "split": "eval", "source": "A73", "boxes": []},
        {"frame_file": "b.jpg", "split": "eval", "source": "A73", "boxes": []},
        {"frame_file": "c.jpg", "split": "pool", "source": "A73", "boxes": []},
        {"frame_file": "d.jpg", "split": "eval", "source": "A73", "boxes": []},
    ])
    result, _weights = _result_and_weights(tmp_path)
    seen: list[dict] = []

    class FakeModel:
        def predict(self, img, **kw):
            seen.append(dict(kw))
            return [_FakeRes()]

    monkeypatch.setattr(EP, "load_yolo", lambda path: FakeModel())

    frames_list = tmp_path / "frames.txt"
    frames_list.write_text("d.jpg\n\nb.jpg\n", encoding="utf-8", newline="\n")
    out = tmp_path / "preds.jsonl"
    assert EP.main([
        "--a-root", str(a_root), "--objects", str(objs), "--split", "eval",
        "--model", "v1=" + str(result), "--augment",
        "--frames-list", str(frames_list), "--out", str(out),
    ]) == 0
    rows = _read_jsonl(out)
    assert [r["frame_file"] for r in rows] == ["d.jpg", "b.jpg"]
    assert seen and all(c.get("augment") is True for c in seen)
    meta = json.loads(Path(str(out) + ".meta.json").read_text(encoding="utf-8"))
    assert meta["augment"] is True
    assert meta["frames_list"]["path"] == str(frames_list)
    assert meta["frames_list"]["sha256"] == _sha_file(frames_list)
    assert meta["n_frames"] == 2

    seen.clear()
    out_default = tmp_path / "preds_default.jsonl"
    assert EP.main([
        "--a-root", str(a_root), "--objects", str(objs), "--split", "eval",
        "--model", "v1=" + str(result), "--out", str(out_default),
    ]) == 0
    assert [r["frame_file"] for r in _read_jsonl(out_default)] == ["a.jpg", "b.jpg", "d.jpg"]
    assert seen and all("augment" not in c for c in seen)
    meta_d = json.loads(Path(str(out_default) + ".meta.json").read_text(encoding="utf-8"))
    assert meta_d["augment"] is False
    assert meta_d["frames_list"] is None

    bad = tmp_path / "bad.txt"
    bad.write_text("a.jpg\nmissing.jpg\nc.jpg\n", encoding="utf-8", newline="\n")
    out_bad = tmp_path / "preds_bad.jsonl"
    with pytest.raises(SystemExit) as ei:
        EP.main([
            "--a-root", str(a_root), "--objects", str(objs), "--split", "eval",
            "--model", "v1=" + str(result),
            "--frames-list", str(bad), "--out", str(out_bad),
        ])
    assert ei.value.code == 2
    err = capsys.readouterr().err
    assert "missing.jpg" in err and "c.jpg" in err
    assert not out_bad.exists()


def test_proposals_skip_overlap_agree_context_and_done_merge(tmp_path, capsys):
    hit = "f_hit.jpg"
    skip = "f_skip.jpg"
    merge = "f_merge.jpg"
    lone = "f_noreview.jpg"
    car_a = [10, 10, 60, 60]
    fp_box = [70, 10, 120, 60]
    car_b = [200, 10, 260, 70]
    car_b2 = [202, 12, 258, 68]
    van_box = [300, 20, 380, 100]
    ped_box = [400, 10, 440, 90]
    dup_box = [450, 10, 490, 50]
    new_box = [500, 10, 560, 80]
    new_box_b = [501, 11, 559, 79]
    merge_old = [10, 10, 40, 40]
    merge_new = [80, 10, 130, 50]

    union = tmp_path / "union.jsonl"
    _jsonl(union, [
        {"frame_file": skip, "image_wh": [160, 120], "clusters": [_cl(car_a, "car")]},
        {"frame_file": hit, "image_wh": [160, 120], "clusters": [
            _cl(car_a, "car"),
            _cl(fp_box, "truck"),
            _cl(car_b, "car"),
            _cl(car_b2, "car"),
            _cl(van_box, "bus"),
            _cl(ped_box, "traffic sign"),
            _cl(dup_box, "bicycle"),
        ]},
        {"frame_file": merge, "image_wh": [160, 120], "clusters": [_cl(merge_old, "car")]},
    ])
    preds = tmp_path / "preds.jsonl"
    _jsonl(preds, [
        {"frame_file": skip, "image_wh": [160, 120], "models": {
            "m1": [{"label": "car", "confidence": 0.2, "xyxy": [500, 10, 540, 40]}],
        }},
        {"frame_file": lone, "image_wh": [160, 120], "models": {
            "m1": [{"label": "car", "confidence": 0.2, "xyxy": new_box}],
        }},
        {"frame_file": hit, "image_wh": [160, 120], "models": {
            "m1": [
                {"label": "car", "confidence": 0.2, "xyxy": list(car_a)},
                {"label": "truck", "confidence": 0.2, "xyxy": list(fp_box)},
                {"label": "bicycle", "confidence": 0.2, "xyxy": list(dup_box)},
                {"label": "car", "confidence": 0.3, "xyxy": list(new_box)},
            ],
            "m2": [
                {"label": "car", "confidence": 0.25, "xyxy": list(new_box_b)},
            ],
        }},
        {"frame_file": merge, "image_wh": [200, 100], "models": {
            "m1": [{"label": "pedestrian", "confidence": 0.15, "xyxy": list(merge_new)}],
        }},
    ])
    hit_boxes = [
        "correct", "false_positive", "correct", "correct", "correct",
        "wrong_class:pedestrian", "duplicate",
    ]
    hit_van = [False, False, False, False, True, False, False]
    done = {"schema": "a73-eval-review-v1", "items": {
        skip: {"boxes": ["correct"], "van": [False], "missed_n": 0, "note": "", "done": True},
        hit: {"boxes": hit_boxes, "van": hit_van, "missed_n": 4, "note": "", "done": True},
        merge: {"boxes": ["correct"], "van": [False], "missed_n": 2, "note": "", "done": True},
    }}
    not_done = {"schema": "a73-eval-review-v1", "items": {
        skip: {"boxes": ["false_positive"], "van": [False], "missed_n": 9, "note": "", "done": False},
        hit: {"boxes": ["false_positive"] * 7, "van": [False] * 7, "missed_n": 0, "note": "", "done": False},
        merge: {"boxes": ["false_positive"], "van": [False], "missed_n": 0, "note": "", "done": False},
    }}
    rev_done = tmp_path / "done.json"
    rev_open = tmp_path / "open.json"
    rev_done.write_text(json.dumps(done), encoding="utf-8")
    rev_open.write_text(json.dumps(not_done), encoding="utf-8")

    parsed = []
    summaries = []
    for i, order in enumerate(([rev_done, rev_open], [rev_open, rev_done])):
        out = tmp_path / ("proposals_%d.jsonl" % i)
        assert ER.main([
            "proposals", "--union", str(union), "--preds", str(preds),
            "--review", *[str(p) for p in order], "--iou", "0.5", "--out", str(out),
        ]) == 0
        parsed.append(_read_jsonl(out))
        summaries.append(json.loads(capsys.readouterr().out))

    assert parsed[0] == parsed[1]
    rows = parsed[0]
    assert [r["frame_file"] for r in rows] == [hit, merge]
    assert rows[0]["missed_n"] == 4 and rows[1]["missed_n"] == 2
    assert rows[0]["image_wh"] == [160, 120]
    props = rows[0]["clusters"]
    assert len(props) == 1
    assert set(props[0]["members"]) == {"m1", "m2"}
    assert props[0]["label"] == "car"
    assert props[0]["rep_xyxy"] == [float(v) for v in new_box]
    dropped = {tuple(car_a), tuple(fp_box), tuple(dup_box)}
    assert tuple(props[0]["rep_xyxy"]) not in dropped
    ctx = rows[0]["context"]
    assert [c["label"] for c in ctx] == ["car", "car", "car", "pedestrian"]
    assert ctx[0]["xyxy"] == car_a
    assert ctx[1]["xyxy"] == car_b
    assert ctx[2]["xyxy"] == van_box
    assert ctx[2]["label"] == "car"
    assert ctx[3]["xyxy"] == ped_box
    assert all(c["label"] != "truck" for c in ctx)
    assert all(c["label"] != "bicycle" for c in ctx)
    assert len(rows[1]["clusters"]) == 1
    assert rows[1]["clusters"][0]["rep_xyxy"] == [float(v) for v in merge_new]
    assert summaries[0]["frames"] == 2
    assert summaries[0]["sum_missed_n"] == 6
    assert summaries[0]["total_proposals"] == 2
    assert summaries[0]["proposals_per_frame"] == [
        {"frame_file": hit, "proposals": 1},
        {"frame_file": merge, "proposals": 1},
    ]
    assert summaries[0] == summaries[1]


def test_html_proposals_page_context_and_card_default(tmp_path):
    ff = "s/f0.jpg"
    a_root = tmp_path / "A"
    _write_jpg(a_root / ff)
    proposal = {
        "rep_xyxy": [40, 10, 90, 70],
        "label": "car",
        "max_conf": 0.3,
        "members": {"m1": {"label": "car", "confidence": 0.3, "xyxy": [40, 10, 90, 70]}},
    }
    context = [{"xyxy": [5, 6, 30, 40], "label": "car"}]
    proposals = tmp_path / "proposals.jsonl"
    _jsonl(proposals, [{
        "frame_file": ff, "image_wh": [160, 120], "missed_n": 3,
        "clusters": [proposal], "context": context,
    }])
    objs = tmp_path / "objects.jsonl"
    _jsonl(objs, [{"frame_file": ff, "split": "eval", "source": "A73", "boxes": []}])
    out_dir = tmp_path / "pages"
    assert ER.main([
        "html-proposals", "--a-root", str(a_root), "--proposals", str(proposals),
        "--objects", str(objs), "--label", "missed", "--out-dir", str(out_dir),
    ]) == 0
    page_path = out_dir / "a73_eval_review_pmissed.html"
    page = page_path.read_text(encoding="utf-8")
    assert "a73_eval_review_pmissed.json" in page
    assert "const PAGE = 0;" in page
    assert "ĐỀ XUẤT" in page and "box xám nét đứt" in page
    assert page.index("ĐỀ XUẤT") < page.index("Hướng dẫn đánh giá")
    assert "<b>missed (counted earlier) = 3</b>" in page
    assert 'class="missed_n" min="0" value="3"' in page
    rects = re.findall(r"<rect class=\"context\"[^>]*>", page)
    assert len(rects) == 1
    assert 'stroke="grey"' in rects[0]
    assert 'stroke-width="1"' in rects[0]
    assert 'stroke-dasharray="4 3"' in rects[0]
    assert "data-box" not in rects[0]
    assert "<text" not in rects[0]
    assert page.count("<select") == 1

    rec = {"frame_file": ff, "clusters": [proposal]}
    obj_by = {ff: {"frame_file": ff, "source": "A73"}}
    omitted = ER._card_html(rec, obj_by, {}, a_root)
    explicit_none = ER._card_html(rec, obj_by, {}, a_root, None)
    assert omitted == explicit_none
    assert "stroke-dasharray" not in omitted
    assert "missed (counted earlier)" not in omitted
    assert 'class="context"' not in omitted


def test_proposals_filters_conf_height_and_same_class_containment(tmp_path):
    union = {"frame_file": "s/f0.jpg", "image_wh": [400, 300], "clusters": [
        {"rep_xyxy": [100, 100, 200, 200], "label": "motorcycle", "max_conf": 0.9,
         "members": {"v1": {"label": "motorcycle", "confidence": 0.9, "xyxy": [100, 100, 200, 200]}}}]}
    (tmp_path / "u.jsonl").write_text(json.dumps(union) + chr(10), encoding="utf-8", newline=chr(10))
    rev = {"items": {"s/f0.jpg": {"boxes": ["correct"], "van": [False], "missed_n": 3, "done": True}}}
    (tmp_path / "r.json").write_text(json.dumps(rev), encoding="utf-8")
    def box(xyxy, label, conf):
        return {"label": label, "confidence": conf, "xyxy": xyxy}
    preds = {"frame_file": "s/f0.jpg", "image_wh": [400, 300], "models": {"m1": [
        box([130, 110, 190, 190], "motorcycle", 0.5),   # same class, fully inside known moto, IoU 0.48 -> shifted copy
        box([120, 60, 170, 150], "rider", 0.5),         # rider over the moto: different class -> kept
        box([300, 50, 340, 70], "car", 0.5),            # height 20 px -> dropped by min height
        box([250, 150, 330, 260], "car", 0.10),         # low conf -> dropped
        box([20, 150, 90, 260], "pedestrian", 0.30),    # genuine new object -> kept
    ]}}
    (tmp_path / "p.jsonl").write_text(json.dumps(preds) + chr(10), encoding="utf-8", newline=chr(10))
    out = tmp_path / "o.jsonl"
    assert ER.main(["proposals", "--union", str(tmp_path / "u.jsonl"), "--preds", str(tmp_path / "p.jsonl"),
                    "--review", str(tmp_path / "r.json"), "--out", str(out), "--min-conf", "0.15",
                    "--min-height-px", "25", "--contain-same-class", "0.7"]) == 0
    row = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
    assert sorted(c["label"] for c in row["clusters"]) == ["pedestrian", "rider"]
    out2 = tmp_path / "o2.jsonl"
    assert ER.main(["proposals", "--union", str(tmp_path / "u.jsonl"), "--preds", str(tmp_path / "p.jsonl"),
                    "--review", str(tmp_path / "r.json"), "--out", str(out2)]) == 0
    assert len(json.loads(out2.read_text(encoding="utf-8").splitlines()[0])["clusters"]) == 5  # filters off by default
