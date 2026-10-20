"""Task R1: pooled multi-model eval review (union / html / score / predict)."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

PKG = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PKG / "dataset" / "a73")]

import a73_eval_predict as EP  # noqa: E402
import a73_eval_review as ER  # noqa: E402


def _write_jpg(path: Path, h: int = 120, w: int = 160) -> None:
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = (30, 60, 90)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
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


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()


def test_union_agree_same_model_vote_order(tmp_path):
    preds = tmp_path / "preds.jsonl"
    rows = [
        {
            "frame_file": "f1.jpg", "image_wh": [100, 100],
            "models": {
                "m1": [{"label": "car", "confidence": 0.9, "xyxy": [10, 10, 50, 50]}],
                "m2": [{"label": "truck", "confidence": 0.55, "xyxy": [12, 12, 52, 52]}],
                "m3": [{"label": "truck", "confidence": 0.55, "xyxy": [11, 11, 51, 51]}],
            },
        },
        {
            "frame_file": "f2.jpg", "image_wh": [100, 100],
            "models": {
                "m1": [
                    {"label": "car", "confidence": 0.95, "xyxy": [0, 0, 40, 40]},
                    {"label": "bus", "confidence": 0.90, "xyxy": [5, 5, 45, 45]},
                ],
            },
        },
        {
            "frame_file": "f3.jpg", "image_wh": [200, 200],
            "models": {
                "m1": [
                    {"label": "traffic sign", "confidence": 0.99, "xyxy": [0, 0, 80, 80]},
                    {"label": "car", "confidence": 0.5, "xyxy": [0, 0, 30, 30]},
                    {"label": "pedestrian", "confidence": 0.5, "xyxy": [100, 100, 190, 190]},
                ],
            },
        },
    ]
    preds.write_text(chr(10).join(json.dumps(r) for r in rows) + chr(10), encoding="utf-8", newline=chr(10))
    out = tmp_path / "union.jsonl"
    assert ER.main(["union", "--preds", str(preds), "--iou", "0.5", "--out", str(out)]) == 0
    urows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]
    c1 = urows[0]["clusters"]
    assert len(c1) == 1
    assert len(c1[0]["members"]) == 3
    assert c1[0]["label"] == "truck"
    assert len(urows[1]["clusters"]) == 2
    labs = [c["label"] for c in urows[2]["clusters"]]
    assert labs[0] == "pedestrian"
    assert labs[1] == "car"
    assert labs[2] == "traffic sign"


def test_html_chunk_pages_keys_and_no_model_names(tmp_path):
    a_root = tmp_path / "A"
    frames = []
    for i in range(3):
        ff = "sess/f%d.jpg" % i
        _write_jpg(a_root / ff)
        frames.append({
            "frame_file": ff, "image_wh": [160, 120],
            "clusters": [{
                "rep_xyxy": [10, 10, 60, 60], "label": "car", "max_conf": 0.9,
                "members": {
                    "v1": {"label": "car", "confidence": 0.9, "xyxy": [10, 10, 60, 60]},
                    "d1": {"label": "car", "confidence": 0.8, "xyxy": [11, 11, 61, 61]},
                },
            }],
        })
    union = tmp_path / "union.jsonl"
    union.write_text(chr(10).join(json.dumps(r) for r in frames) + chr(10), encoding="utf-8", newline=chr(10))
    objs = tmp_path / "objects.jsonl"
    obj_rows = [
        {"frame_file": f["frame_file"], "split": "eval",
         "source": "A73" if i < 2 else "dashcam", "boxes": []}
        for i, f in enumerate(frames)
    ]
    objs.write_text(chr(10).join(json.dumps(r) for r in obj_rows) + chr(10), encoding="utf-8", newline=chr(10))
    q = tmp_path / "queue.csv"
    _queue_csv(q, [
        {"split": "eval", "lighting": "day" if i == 0 else "night",
         "source": obj_rows[i]["source"], "session": "sess",
         "frame_file": frames[i]["frame_file"], "video_ms": "1"}
        for i in range(3)
    ])
    out_dir = tmp_path / "pages"
    assert ER.main([
        "html", "--a-root", str(a_root), "--union", str(union), "--objects", str(objs),
        "--queue", str(q), "--chunk", "2", "--seed", "17", "--out-dir", str(out_dir),
    ]) == 0
    p1 = out_dir / "a73_eval_review_p01.html"
    p2 = out_dir / "a73_eval_review_p02.html"
    assert p1.is_file() and p2.is_file()
    h1 = p1.read_text(encoding="utf-8")
    h2 = p2.read_text(encoding="utf-8")
    assert "a73-eval-review-p01-" in h1
    assert "a73-eval-review-p02-" in h2
    assert "a73_eval_review_p01.json" in h1
    assert "a73_eval_review_p02.json" in h2
    assert "a73-eval-review-v1" in h1
    assert "pagelinks" in h1 and "a73_eval_review_p02.html" in h1
    assert 'class="van"' in h1 or ("class=" + chr(34) + "van" + chr(34)) in h1
    assert "missed_n" in h1
    assert "9" in h1
    # model ids must not appear as UI labels (schema name a73-eval-review-v1 is ok)
    scrub = h1.replace("a73-eval-review-v1", "")
    assert "v1" not in scrub and "d1" not in scrub
    assert "members" not in h1
    assert h1.count('class="card"') == 2 or h1.count("class=" + chr(34) + "card" + chr(34)) == 2
    assert h2.count('class="card"') == 1 or h2.count("class=" + chr(34) + "card" + chr(34)) == 1


def test_score_precision_recall_van_duplicate_missed(tmp_path):
    union_rows = [{
        "frame_file": "x.jpg", "image_wh": [100, 100],
        "clusters": [
            {
                "rep_xyxy": [0, 0, 40, 40], "label": "car", "max_conf": 0.9,
                "members": {
                    "m1": {"label": "car", "confidence": 0.9, "xyxy": [0, 0, 40, 40]},
                    "m2": {"label": "truck", "confidence": 0.8, "xyxy": [1, 1, 41, 41]},
                },
            },
            {
                "rep_xyxy": [50, 50, 80, 80], "label": "bus", "max_conf": 0.7,
                "members": {
                    "m1": {"label": "bus", "confidence": 0.7, "xyxy": [50, 50, 80, 80]},
                },
            },
            {
                "rep_xyxy": [10, 60, 50, 100], "label": "truck", "max_conf": 0.6,
                "members": {
                    "m1": {"label": "car", "confidence": 0.6, "xyxy": [10, 60, 50, 100]},
                    "v1": {"label": "bus", "confidence": 0.55, "xyxy": [11, 61, 51, 99]},
                },
            },
        ],
    }]
    union = tmp_path / "union.jsonl"
    union.write_text(json.dumps(union_rows[0]) + chr(10), encoding="utf-8", newline=chr(10))
    preds = tmp_path / "preds.jsonl"
    preds.write_text(
        json.dumps({"frame_file": "x.jpg", "image_wh": [100, 100], "models": {}}) + chr(10),
        encoding="utf-8", newline=chr(10),
    )
    objs = tmp_path / "objects.jsonl"
    objs.write_text(json.dumps({
        "frame_file": "x.jpg", "split": "eval", "source": "A73",
        "boxes": [{"label": "car", "xyxy": [11, 61, 51, 99], "vehicle_type": "minibus_van"}],
    }) + chr(10), encoding="utf-8", newline=chr(10))
    q = tmp_path / "q.csv"
    _queue_csv(q, [{"split": "eval", "lighting": "day", "source": "A73",
                    "session": "s", "frame_file": "x.jpg", "video_ms": "1"}])
    review = {
        "schema": "a73-eval-review-v1", "page": 1,
        "items": {
            "x.jpg": {
                "boxes": ["correct", "duplicate", "wrong_class:car"],
                "van": [False, False, True],
                "missed_n": 2,
                "note": "",
                "done": True,
            },
        },
    }
    rev = tmp_path / "p01.json"
    rev.write_text(json.dumps(review), encoding="utf-8")
    out = tmp_path / "score.json"
    assert ER.main([
        "score", "--union", str(union), "--preds", str(preds), "--objects", str(objs),
        "--queue", str(q), "--review", str(rev), "--out", str(out),
    ]) == 0
    s = json.loads(out.read_text(encoding="utf-8"))
    assert s["object_clusters"] == 2
    assert s["pooled_recall_denominator"] == 4
    assert s["models"]["m1"]["tp"] == 2
    assert s["models"]["m1"]["fp"] == 1
    assert s["models"]["m1"]["n_members"] == 3
    assert s["models"]["m1"]["precision"] == pytest.approx(2 / 3)
    assert s["models"]["m1"]["recall"] == pytest.approx(2 / 4)
    assert s["models"]["m1"]["recall_pool_only"] == pytest.approx(2 / 2)
    assert s["models"]["m2"]["tp"] == 0
    assert s["models"]["m2"]["wrong_class"] == 1
    assert s["models"]["m2"]["precision"] == pytest.approx(0.0)
    assert s["van"]["n_clusters"] == 1
    assert s["models"]["v1"]["tp"] == 1
    assert s["van"]["v1_vehicle_type"].get("minibus_van") == 1
    assert s["review_stats"]["missed_n_sum"] == 2
    assert s["review_stats"]["frames_done"] == 1


def test_predict_monkeypatch_meta_sha_overwrite(tmp_path, monkeypatch):
    a_root = tmp_path / "A"
    ff = "s/a.jpg"
    _write_jpg(a_root / ff, h=80, w=100)
    objs = tmp_path / "objects.jsonl"
    objs.write_text(json.dumps({
        "frame_file": ff, "split": "eval", "source": "A73", "boxes": [],
    }) + chr(10), encoding="utf-8", newline=chr(10))
    with objs.open("a", encoding="utf-8", newline=chr(10)) as fh:
        fh.write(json.dumps({
            "frame_file": "other.jpg", "split": "pool", "source": "A73", "boxes": [],
        }) + chr(10))

    weights = tmp_path / "w.pt"
    weights.write_bytes(b"fake-weights-bytes")
    wsha = _sha_file(weights)
    result = tmp_path / "result.json"
    result.write_text(json.dumps({
        "model": "toy",
        "best_pt": {"path": str(weights), "sha256": wsha},
    }), encoding="utf-8")

    class _T:
        def __init__(self, v):
            self._v = v

        def tolist(self):
            return self._v

    class FakeBoxes:
        def __init__(self):
            self.xyxy = _T([[1.14, 2.16, 30.17, 40.19]])
            self.conf = _T([0.87])
            self.cls = _T([2])

        def __len__(self):
            return 1

    class FakeRes:
        names = {0: "pedestrian", 1: "rider", 2: "car"}
        boxes = FakeBoxes()

    class FakeModel:
        def predict(self, img, imgsz=960, conf=0.25, half=False, verbose=False):
            return [FakeRes()]

    monkeypatch.setattr(EP, "load_yolo", lambda path: FakeModel())

    out = tmp_path / "preds.jsonl"
    assert EP.main([
        "--a-root", str(a_root), "--objects", str(objs), "--split", "eval",
        "--model", "v1=" + str(result), "--imgsz", "960", "--conf", "0.25", "--half",
        "--out", str(out),
    ]) == 0
    rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 1
    assert rows[0]["frame_file"] == ff
    assert rows[0]["image_wh"] == [100, 80]
    box = rows[0]["models"]["v1"][0]
    assert box["label"] == "car"
    assert box["xyxy"] == [1.1, 2.2, 30.2, 40.2]
    meta = json.loads(Path(str(out) + ".meta.json").read_text(encoding="utf-8"))
    assert meta["imgsz"] == 960 and meta["conf"] == 0.25 and meta["half"] is True
    assert meta["models"][0]["name"] == "v1"
    assert meta["models"][0]["weights_sha256"] == wsha

    with pytest.raises(SystemExit):
        EP.main([
            "--a-root", str(a_root), "--objects", str(objs), "--split", "eval",
            "--model", "v1=" + str(result), "--out", str(out),
        ])

    bad = tmp_path / "result_bad.json"
    bad.write_text(json.dumps({
        "model": "toy",
        "best_pt": {"path": str(weights), "sha256": "0" * 64},
    }), encoding="utf-8")
    out2 = tmp_path / "preds2.jsonl"
    with pytest.raises(SystemExit) as ei:
        EP.main([
            "--a-root", str(a_root), "--objects", str(objs), "--split", "eval",
            "--model", "v1=" + str(bad), "--out", str(out2),
        ])
    assert ei.value.code == 2


def test_split_not_done_frames_prefilled_and_score_prefers_done(tmp_path):
    a_root = tmp_path / "A"
    frames = []
    for i in range(5):
        ff = "sess/f%d.jpg" % i
        _write_jpg(a_root / ff)
        n_cl = [1, 4, 1, 1, 3][i]
        frames.append({"frame_file": ff, "image_wh": [160, 120], "clusters": [
            {"rep_xyxy": [10 + k, 10, 60 + k, 60], "label": "car", "max_conf": 0.9,
             "members": {"v1": {"label": "car", "confidence": 0.9, "xyxy": [10 + k, 10, 60 + k, 60]}}}
            for k in range(n_cl)]})
    union = tmp_path / "union.jsonl"
    union.write_text(chr(10).join(json.dumps(r) for r in frames) + chr(10), encoding="utf-8", newline=chr(10))
    objs = tmp_path / "objects.jsonl"
    objs.write_text(chr(10).join(json.dumps({"frame_file": f["frame_file"], "split": "eval", "source": "A73", "boxes": []})
                                 for f in frames) + chr(10), encoding="utf-8", newline=chr(10))
    page_export = {"schema": "a73-eval-review-v1", "page": 1, "items": {
        "sess/f0.jpg": {"boxes": ["correct"], "van": [False], "missed_n": 0, "note": "", "done": True},
        "sess/f1.jpg": {"boxes": ["correct", "false_positive", "duplicate", "correct"], "van": [True, False, False, False],
                        "missed_n": 2, "note": "dở", "done": False},
        "sess/f2.jpg": {"boxes": ["correct"], "van": [False], "missed_n": 0, "note": "", "done": False},
        "sess/f3.jpg": {"boxes": ["correct"], "van": [False], "missed_n": 0, "note": "", "done": False},
        "sess/f4.jpg": {"boxes": ["correct"] * 3, "van": [False] * 3, "missed_n": 0, "note": "", "done": False},
    }}
    rev = tmp_path / "p01.json"
    rev.write_text(json.dumps(page_export), encoding="utf-8")
    out_dir = tmp_path / "split"
    assert ER.main(["split", "--a-root", str(a_root), "--union", str(union), "--objects", str(objs),
                    "--review", str(rev), "--page", "1", "--chunk", "100", "--parts", "2", "--out-dir", str(out_dir)]) == 0
    pa = (out_dir / "a73_eval_review_p01a.html").read_text(encoding="utf-8")
    pb = (out_dir / "a73_eval_review_p01b.html").read_text(encoding="utf-8")
    # f0 is done -> in neither page; 4 not-done frames split by box count (4+1 | 1+3), order kept
    assert "sess/f0.jpg" not in pa and "sess/f0.jpg" not in pb
    assert "sess/f1.jpg" in pa and "sess/f2.jpg" in pa and "sess/f3.jpg" in pb and "sess/f4.jpg" in pb
    assert "a73-eval-review-p01a-" in pa and "a73_eval_review_p01b.json" in pb
    assert "a73_eval_review_p01b.html" in pa and "a73_eval_review_p01a.html" in pb
    # prefill: verdicts, van tick, missed count, note
    assert '<option value="false_positive" selected>' in pa and '<option value="duplicate" selected>' in pa
    assert "checked/>" in pa and 'value="2"' in pa and 'value="dở"' in pa
    assert "const PAGE = 1;" in pa
    # score: the not-done copy in the page export must not overwrite a done split-page item (either order)
    split_export = {"schema": "a73-eval-review-v1", "page": 1, "items": {
        "sess/f1.jpg": {"boxes": ["false_positive"] * 4, "van": [False] * 4, "missed_n": 0, "note": "", "done": True}}}
    sp = tmp_path / "p01a.json"
    sp.write_text(json.dumps(split_export), encoding="utf-8")
    for order, name in (([sp, rev], "s1.json"), ([rev, sp], "s2.json")):
        out = tmp_path / name
        assert ER.main(["score", "--union", str(union), "--preds", str(union), "--objects", str(objs),
                        "--review", *map(str, order), "--out", str(out), "--dedup-iou", "0"]) == 0
        r = json.loads(out.read_text(encoding="utf-8"))
        assert r["models"]["v1"]["fp"] == 4  # the 4 boxes of f1 judged false_positive in the done split export


def test_split_without_review_takes_every_frame_of_the_page(tmp_path):
    a_root = tmp_path / "A"
    frames = []
    for i in range(6):
        ff = "s/f%d.jpg" % i
        _write_jpg(a_root / ff)
        frames.append({"frame_file": ff, "image_wh": [160, 120], "clusters": [
            {"rep_xyxy": [10, 10, 60, 60], "label": "car", "max_conf": 0.9,
             "members": {"v1": {"label": "car", "confidence": 0.9, "xyxy": [10, 10, 60, 60]}}}]})
    union = tmp_path / "union.jsonl"
    union.write_text(chr(10).join(json.dumps(r) for r in frames) + chr(10), encoding="utf-8", newline=chr(10))
    objs = tmp_path / "objects.jsonl"
    objs.write_text(chr(10).join(json.dumps({"frame_file": f["frame_file"], "split": "eval", "source": "A73", "boxes": []})
                                 for f in frames) + chr(10), encoding="utf-8", newline=chr(10))
    out_dir = tmp_path / "split"
    assert ER.main(["split", "--a-root", str(a_root), "--union", str(union), "--objects", str(objs),
                    "--page", "2", "--chunk", "3", "--parts", "2", "--out-dir", str(out_dir)]) == 0
    pa = (out_dir / "a73_eval_review_p02a.html").read_text(encoding="utf-8")
    pb = (out_dir / "a73_eval_review_p02b.html").read_text(encoding="utf-8")
    got = [ff for ff in ("s/f3.jpg", "s/f4.jpg", "s/f5.jpg") if ff in pa or ff in pb]
    assert got == ["s/f3.jpg", "s/f4.jpg", "s/f5.jpg"] and "s/f0.jpg" not in pa + pb
    assert "a73_eval_review_p02a.json" in pa and "const PAGE = 2;" in pb


def test_score_dedups_same_object_double_detection(tmp_path):
    # one model (d1) emits car + truck boxes on the same object (class-wise NMS) -> two clusters; reviewer marks the
    # truck cluster wrong_class:car. With dedup the object is counted once and d1 gets one TP, not two.
    frames = [{"frame_file": "s/f0.jpg", "image_wh": [160, 120], "clusters": [
        {"rep_xyxy": [10, 10, 60, 60], "label": "car", "max_conf": 0.9, "members": {
            "v1": {"label": "car", "confidence": 0.9, "xyxy": [10, 10, 60, 60]},
            "d1": {"label": "car", "confidence": 0.8, "xyxy": [10, 10, 60, 60]}}},
        {"rep_xyxy": [11, 11, 61, 61], "label": "truck", "max_conf": 0.6, "members": {
            "d1": {"label": "truck", "confidence": 0.6, "xyxy": [11, 11, 61, 61]}}},
        {"rep_xyxy": [12, 10, 62, 60], "label": "car", "max_conf": 0.5, "members": {
            "d1": {"label": "car", "confidence": 0.5, "xyxy": [12, 10, 62, 60]}}},
    ]}]
    union = tmp_path / "union.jsonl"
    union.write_text(json.dumps(frames[0]) + chr(10), encoding="utf-8", newline=chr(10))
    objs = tmp_path / "objects.jsonl"
    objs.write_text(json.dumps({"frame_file": "s/f0.jpg", "split": "eval", "source": "A73", "boxes": []}) + chr(10),
                    encoding="utf-8", newline=chr(10))
    rev = tmp_path / "rev.json"
    rev.write_text(json.dumps({"items": {"s/f0.jpg": {"boxes": ["correct", "wrong_class:car", "correct"],
                                                      "van": [False] * 3, "missed_n": 0, "done": True}}}), encoding="utf-8")
    res = {}
    for iou in ("0.5", "0"):
        out = tmp_path / ("s%s.json" % iou)
        assert ER.main(["score", "--union", str(union), "--preds", str(union), "--objects", str(objs),
                        "--review", str(rev), "--out", str(out), "--dedup-iou", iou]) == 0
        res[iou] = json.loads(out.read_text(encoding="utf-8"))
    on, off = res["0.5"], res["0"]
    assert on["object_clusters"] == 1 and off["object_clusters"] == 3
    assert on["models"]["d1"]["tp"] == 1 and on["models"]["d1"]["fp"] == 1  # 0.8 car TP, 0.5 car demoted, truck wrong
    assert on["models"]["d1"]["wrong_class"] == 1 and on["models"]["d1"]["n_members"] == 3
    assert off["models"]["d1"]["tp"] == 2
    assert on["models"]["v1"]["tp"] == 1 and on["models"]["v1"]["recall_pool_only"] == 1.0
    assert on["dedup"]["extra_tp_boxes_demoted"] == 1
