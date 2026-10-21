"""T6 scoring: score-model, unjudged review page, fold AP bootstrap. Synthetic only."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PKG / "dataset" / "a73"), str(PKG / "machine" / "exp")]

import a73_eval_review as ER  # noqa: E402
import a73_fold_ap as FA  # noqa: E402
import a73_remap_baseline as RB  # noqa: E402


def _jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8", newline="\n")


def _write_jpg(path: Path, h: int = 120, w: int = 160) -> None:
    import cv2
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = (30, 60, 90)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    assert ok
    path.write_bytes(buf.tobytes())


def _cluster(xyxy, label, members=None):
    return {
        "rep_xyxy": list(xyxy),
        "label": label,
        "max_conf": 0.9,
        "members": members or {},
    }


def _member(label, xyxy, conf=0.9):
    return {"label": label, "confidence": conf, "xyxy": list(xyxy)}


def _review(items):
    return {"schema": "a73-eval-review-v1", "page": 1, "items": items}


def _done(verdicts, missed=0):
    return {
        "boxes": list(verdicts),
        "van": [False] * len(verdicts),
        "missed_n": missed,
        "note": "",
        "done": True,
    }


def _pred(frame, boxes, model="new", source=None):
    row = {"frame_file": frame, "image_wh": [200, 200], "models": {model: boxes}}
    if source:
        row["source"] = source
    return row


def _score(tmp: Path, union, reviews, preds, model="new", **extra):
    tmp.mkdir(parents=True, exist_ok=True)
    _jsonl(tmp / "union.jsonl", union)
    (tmp / "review.json").write_text(json.dumps(_review(reviews)), encoding="utf-8", newline="\n")
    _jsonl(tmp / "preds.jsonl", preds)
    out = tmp / "score.json"
    argv = [
        "score-model", "--union", str(tmp / "union.jsonl"), "--reviews", str(tmp / "review.json"),
        "--preds", str(tmp / "preds.jsonl"), "--model", model, "--out", str(out),
    ]
    unjudged = extra.pop("unjudged", None)
    if unjudged:
        argv.extend(["--unjudged-out", str(unjudged)])
    for key, value in extra.items():
        argv.extend(["--" + key.replace("_", "-"), str(value)])
    assert ER.main(argv) == 0
    return json.loads(out.read_text(encoding="utf-8"))


def test_score_model_min_conf_drops_boxes_before_match(tmp_path):
    car = [0, 0, 10, 10]
    far = [80, 80, 100, 100]
    union = [
        {"frame_file": "tp.jpg", "source": "A73", "clusters": [_cluster(car, "car")]},
        {"frame_file": "fp.jpg", "source": "A73", "clusters": [_cluster(car, "car")]},
        {"frame_file": "uj.jpg", "source": "A73", "clusters": [_cluster(car, "car")]},
        {"frame_file": "keep.jpg", "source": "A73", "clusters": [_cluster(car, "car")]},
    ]
    reviews = {
        "tp.jpg": _done(["correct"]),
        "fp.jpg": _done(["correct"]),
        "uj.jpg": _done(["correct"]),
        "keep.jpg": _done(["correct"]),
    }
    preds = [
        _pred("tp.jpg", [_member("car", car, 0.24)]),
        _pred("fp.jpg", [_member("bus", car, 0.2)]),
        _pred("uj.jpg", [_member("car", far, 0.1)]),
        _pred("keep.jpg", [_member("car", car, 0.25)]),
    ]
    default = _score(tmp_path / "default", union, reviews, preds)
    explicit = _score(tmp_path / "zero", union, reviews, preds, min_conf=0.0)
    dropped = _score(tmp_path / "c025", union, reviews, preds, min_conf=0.25, unjudged=tmp_path / "c025" / "uj.jsonl")
    assert default["min_conf"] == 0.0
    assert default["tp"] == 2 and default["fp"] == 1 and default["unjudged"] == 1
    assert explicit["tp"] == default["tp"] and explicit["fp"] == default["fp"] and explicit["unjudged"] == default["unjudged"]
    assert dropped["min_conf"] == 0.25
    assert dropped["tp"] == 1 and dropped["fp"] == 0 and dropped["unjudged"] == 0
    by_frame = {fr["frame_file"]: fr for fr in dropped["per_frame"]}
    assert by_frame["tp.jpg"]["conf"] == []
    assert by_frame["fp.jpg"]["conf"] == []
    assert by_frame["uj.jpg"]["conf"] == []
    assert by_frame["keep.jpg"]["conf"] == [0.25]
    assert by_frame["keep.jpg"]["tp"] == [1]
    lines = [
        json.loads(line)
        for line in (tmp_path / "c025" / "uj.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert lines == []


def test_auto_mislocalized_overlap_is_fp_isolated_stays_unjudged(tmp_path):
    """IoU 0.3 with a true object, or a centre inside one, is FP reason mislocalized.

    An isolated box, and a box that only overlaps a cluster judged not an object, stay unjudged.
    The flag defaults off, so the same boxes stay unjudged.
    """
    obj = [0.0, 0.0, 10.0, 10.0]
    loose = [0.0, 0.0, 10.0, 100.0 / 3.0]  # IoU 0.3, centre outside the object
    inner = [4.0, 4.0, 6.0, 6.0]  # centre inside, IoU well below 0.3
    isolated = [200.0, 200.0, 210.0, 210.0]
    not_obj = [300.0, 300.0, 310.0, 310.0]
    not_obj_loose = [300.0, 300.0, 310.0, 300.0 + 100.0 / 3.0]
    assert abs(ER.iou_xyxy(obj, loose) - 0.3) < 1e-9
    assert ER.iou_xyxy(obj, loose) < 0.5
    loose_cy = (loose[1] + loose[3]) / 2.0
    assert not (obj[1] <= loose_cy <= obj[3])
    assert ER.iou_xyxy(obj, inner) < 0.3
    inner_c = ((inner[0] + inner[2]) / 2.0, (inner[1] + inner[3]) / 2.0)
    assert obj[0] <= inner_c[0] <= obj[2] and obj[1] <= inner_c[1] <= obj[3]
    union = [{"frame_file": "f.jpg", "source": "A73", "clusters": [
        _cluster(obj, "car"),
        _cluster(not_obj, "bus"),
    ]}]
    reviews = {"f.jpg": _done(["correct", "false_positive"])}
    preds = [_pred("f.jpg", [
        _member("bus", loose, 0.4),
        _member("truck", inner, 0.35),
        _member("car", isolated, 0.3),
        _member("car", not_obj_loose, 0.2),
    ])]
    default = _score(tmp_path / "off", union, reviews, preds, unjudged=tmp_path / "off" / "uj.jsonl")
    assert default["tp"] == 0 and default["fp"] == 0 and default["unjudged"] == 4
    assert default["auto_mislocalized"] == 0
    hit = _score(
        tmp_path / "on", union, reviews, preds,
        auto_mislocalized=0.3,
        unjudged=tmp_path / "on" / "uj.jsonl",
    )
    assert hit["tp"] == 0
    assert hit["fp"] == 2
    assert hit["unjudged"] == 2
    assert hit["auto_mislocalized"] == 2
    assert hit["per_frame"][0]["conf"] == [0.4, 0.35]
    assert hit["per_frame"][0]["fp"] == [1, 1]
    lines = [
        json.loads(line)
        for line in (tmp_path / "on" / "uj.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert sorted(row["xyxy"][0] for row in lines) == [200.0, 300.0]


def test_score_model_unjudged_out_creates_missing_parent(tmp_path):
    car = [0, 0, 10, 10]
    union = [{"frame_file": "f0.jpg", "source": "A73", "clusters": [_cluster(car, "car")]}]
    reviews = {"f0.jpg": _done(["correct"])}
    preds = [_pred("f0.jpg", [_member("bus", [80, 80, 100, 100], 0.2)])]
    unjudged = tmp_path / "unjudged" / "run.jsonl"
    assert not unjudged.parent.exists()
    doc = _score(tmp_path, union, reviews, preds, unjudged=unjudged)
    assert doc["unjudged"] == 1
    assert unjudged.is_file()
    assert not Path(str(unjudged) + ".partial").exists()


def test_score_model_tp_wrong_class_duplicate_unjudged_and_frames(tmp_path):
    car = [0, 0, 10, 10]
    car_b = [1, 1, 11, 11]
    union = [
        {"frame_file": "f0.jpg", "source": "A73", "clusters": [_cluster(car, "car")]},
        {"frame_file": "f1.jpg", "source": "dashcam", "clusters": [_cluster(car, "car")]},
        {"frame_file": "f2.jpg", "source": "A73", "clusters": [
            _cluster(car, "car"), _cluster(car_b, "car"),
        ]},
        {"frame_file": "f3.jpg", "source": "A73", "clusters": [_cluster(car, "car")]},
        {"frame_file": "skip.jpg", "source": "A73", "clusters": [_cluster(car, "car")]},
    ]
    reviews = {
        "f0.jpg": _done(["correct"]),
        "f1.jpg": _done(["correct"]),
        "f2.jpg": _done(["correct", "correct"]),
        "f3.jpg": _done(["correct"]),
        "skip.jpg": {"boxes": ["correct"], "van": [False], "missed_n": 0, "note": "", "done": False},
    }
    preds = [
        _pred("f0.jpg", [_member("car", car, 0.9), _member("bus", [80, 80, 100, 100], 0.2)]),
        _pred("f1.jpg", [_member("truck", car, 0.8)]),
        _pred("f2.jpg", [_member("car", car, 0.9), _member("car", car_b, 0.4)]),
        _pred("f3.jpg", [_member("car", car, 0.7)]),
        _pred("skip.jpg", [_member("car", car, 0.99)]),
    ]
    unjudged_path = tmp_path / "uj.jsonl"
    doc = _score(tmp_path, union, reviews, preds, unjudged=unjudged_path)
    # f0 TP + unjudged bus; f1 wrong class FP; f2 one object, second box FP; f3 TP; skip not done.
    assert doc["tp"] == 3
    assert doc["fp"] == 2
    assert doc["unjudged"] == 1
    assert doc["precision"] == 3 / 5
    assert doc["precision_unjudged_all_fp"] == 3 / 6
    assert doc["precision_unjudged_all_tp"] == 4 / 6
    assert doc["pooled_object_count"] == 4  # f2 contributes one distinct object
    assert doc["recall"] == 3 / 4
    assert doc["per_source"]["A73"]["tp"] == 3
    assert doc["per_source"]["dashcam"]["fp"] == 1
    assert doc["ap"] > 0
    assert doc["pr"] and doc["per_frame"]
    frame = {fr["frame_file"]: fr for fr in doc["per_frame"]}
    assert "skip.jpg" not in frame
    assert frame["f0.jpg"]["tp"] == [1]
    assert frame["f0.jpg"]["conf"] == [0.9]
    assert frame["f2.jpg"]["tp"] == [1, 0]
    assert frame["f2.jpg"]["fp"] == [0, 1]
    lines = [json.loads(line) for line in unjudged_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 1
    assert lines[0]["frame_file"] == "f0.jpg"
    assert lines[0]["label"] == "bus"
    assert "xyxy" in lines[0] and "conf" in lines[0]
    assert lines[0]["context"]

    frames = tmp_path / "frames.txt"
    frames.write_text("f0.jpg\n", encoding="utf-8", newline="\n")
    only = _score(tmp_path / "fold", union, reviews, preds, frames=frames)
    assert only["tp"] == 1 and only["fp"] == 0 and only["unjudged"] == 1
    assert [fr["frame_file"] for fr in only["per_frame"]] == ["f0.jpg"]


def test_score_model_remap_turns_pedestrian_on_motorcycle_into_rider_tp(tmp_path):
    rider = [10, 10, 40, 80]
    ped = [12, 12, 38, 70]
    moto = [10, 40, 50, 100]
    union = [{"frame_file": "f.jpg", "source": "A73", "clusters": [_cluster(rider, "rider")]}]
    reviews = {"f.jpg": _done(["correct"])}
    preds = [_pred("f.jpg", [_member("pedestrian", ped, 0.9), _member("motorcycle", moto, 0.2)])]
    off = _score(tmp_path / "off", union, reviews, preds, remap="off")
    on = _score(tmp_path / "on", union, reviews, preds, remap="on")
    assert off["tp"] == 0 and off["fp"] == 1 and off["unjudged"] == 1
    assert on["tp"] == 1 and on["fp"] == 0 and on["unjudged"] == 1
    assert on["per_frame"][0]["label"] == ["rider"]
    assert on["per_frame"][0]["tp"] == [1]


def test_score_model_unjudged_review_becomes_judged(tmp_path):
    union = [{"frame_file": "f.jpg", "source": "A73", "clusters": [_cluster([0, 0, 10, 10], "car")]}]
    reviews = {"f.jpg": _done(["correct"])}
    far_xy = [100, 100, 140, 160]
    far = _member("car", far_xy, 0.4)
    preds = [_pred("f.jpg", [_member("car", [0, 0, 10, 10], 0.9), far])]
    _jsonl(tmp_path / "uj_union.jsonl", [{
        "frame_file": "f.jpg",
        "clusters": [{
            "uj_id": "f.jpg#0",
            "label": "car",
            "xyxy": far_xy,
            "members": {"new": {"xyxy": far_xy, "label": "car", "confidence": 0.4}},
        }],
    }])
    item = _done(["correct"])
    item["uj_ids"] = ["f.jpg#0"]
    uj = {"schema": "a73-eval-review-v1", "page": 0, "items": {"f.jpg": item}}
    (tmp_path / "uj.json").write_text(json.dumps(uj), encoding="utf-8", newline="\n")
    doc = _score(
        tmp_path, union, reviews, preds,
        unjudged_reviews=tmp_path / "uj.json",
        unjudged_union=tmp_path / "uj_union.jsonl",
        run_name="new",
    )
    assert doc["tp"] == 2 and doc["fp"] == 0 and doc["unjudged"] == 0


def test_html_unjudged_one_card_per_frame_and_export_schema(tmp_path):
    a_root = tmp_path / "A"
    _write_jpg(a_root / "s" / "f0.jpg")
    _write_jpg(a_root / "s" / "f1.jpg")
    box = [10, 10, 40, 40]
    other = [60, 10, 90, 50]
    context = [{"xyxy": [0, 0, 8, 8], "label": "truck"}]
    _jsonl(tmp_path / "u1.jsonl", [
        {"frame_file": "s/f0.jpg", "xyxy": box, "label": "car", "conf": 0.4, "context": context},
        {"frame_file": "s/f1.jpg", "xyxy": other, "label": "pedestrian", "conf": 0.3},
    ])
    _jsonl(tmp_path / "u2.jsonl", [
        {"frame_file": "s/f0.jpg", "xyxy": box, "label": "car", "conf": 0.35, "context": context},
    ])
    out = tmp_path / "page.html"
    assert ER.main([
        "html-unjudged", "--unjudged", str(tmp_path / "u1.jsonl"), str(tmp_path / "u2.jsonl"),
        "--a-root", str(a_root), "--out", str(out), "--page-label", "uj_A",
    ]) == 0
    page = out.read_text(encoding="utf-8")
    assert page.count('class="card"') == 2
    assert page.count("<select") == 2  # overlapping f0 boxes from two runs are one cluster
    assert page.count('class="context"') == 1
    assert "a73-eval-review-v1" in page
    assert "a73_eval_review_puj_A.json" in page
    assert ">truck<" not in page
    # same export schema string the existing review pages emit
    sample = ER._page_script(0, 1, "abc", "uj_A")
    assert "a73-eval-review-v1" in sample
    assert "a73-eval-review-v1" in page


def _frame(ff, tp, source="A73", label="car", conf=0.9, n_obj=1):
    return {
        "frame_file": ff,
        "source": source,
        "n_obj": n_obj,
        "conf": [conf],
        "tp": [1 if tp else 0],
        "fp": [0 if tp else 1],
        "label": [label],
    }


def _score_doc(fold, model, mask, seed, frames, remap="off"):
    return {
        "schema": "a73-score-model-v1",
        "fold": fold,
        "model": model,
        "mask": mask,
        "seed": seed,
        "remap": remap,
        "per_frame": frames,
    }


def _write_score(path: Path, doc: dict) -> None:
    path.write_text(json.dumps(doc), encoding="utf-8", newline="\n")


def _result(path: Path, model, map50, mask=None, fold=None, job=None):
    doc = {"model": model, "metrics_val": {"mAP50_95": map50}}
    if model == "d4":
        doc["experiment"] = {"job": job, "fold_train": fold, "ignore_mask": mask}
    path.mkdir(parents=True, exist_ok=True)
    (path / "result.json").write_text(json.dumps(doc), encoding="utf-8", newline="\n")


def test_fold_ap_identical_ci_contains_zero_and_better_is_positive(tmp_path):
    frames = [_frame("f%d.jpg" % i, True) for i in range(6)]
    scores = []
    for fold in ("A", "B"):
        for model, remap in (("d4", "off"), ("d1", "on"), ("d1", "off")):
            path = tmp_path / ("%s_%s_%s.json" % (model, fold, remap))
            _write_score(path, _score_doc(fold, model, "on", 17, frames, remap))
            scores.append(path)
    out = tmp_path / "fold.json"
    assert FA.main([
        "--scores", *[str(p) for p in scores],
        "--group-by", "fold,model,mask", "--bootstrap", "200", "--seed", "17", "--out", str(out),
    ]) == 0
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["scoring_method"] == "score-model"
    for fold in ("A", "B"):
        paired = doc["decision"]["paired_d4_minus_d1remap"][fold]
        assert paired["ci95"][0] <= 0 <= paired["ci95"][1]
        assert abs(paired["mean"]) < 1e-9

    better = tmp_path / "better"
    better.mkdir()
    b_scores = []
    good = [_frame("f%d.jpg" % i, True) for i in range(6)]
    bad = [_frame("f%d.jpg" % i, False) for i in range(6)]
    for fold in ("A", "B"):
        d4 = better / ("d4_%s.json" % fold)
        d1 = better / ("d1_%s.json" % fold)
        _write_score(d4, _score_doc(fold, "d4", "on", 17, good, "off"))
        _write_score(d1, _score_doc(fold, "d1", "on", 17, bad, "on"))
        b_scores.extend([d4, d1])
    out_b = better / "fold.json"
    assert FA.main([
        "--scores", *[str(p) for p in b_scores],
        "--bootstrap", "200", "--seed", "17", "--out", str(out_b),
    ]) == 0
    better_doc = json.loads(out_b.read_text(encoding="utf-8"))
    for fold in ("A", "B"):
        ci = better_doc["decision"]["paired_d4_minus_d1remap"][fold]["ci95"]
        assert ci[0] > 0


def test_fold_ap_decision_bdd_guard_and_seed_std(tmp_path):
    good = [_frame("a.jpg", True, "A73", "pedestrian"), _frame("b.jpg", True, "dashcam", "rider")]
    mid = [_frame("a.jpg", True, "A73", "pedestrian"), _frame("b.jpg", False, "dashcam", "rider")]
    scores = []
    for fold in ("A", "B"):
        for seed, frames in ((17, good), (29, mid)):
            path = tmp_path / ("d4_%s_s%s_on.json" % (fold, seed))
            _write_score(path, _score_doc(fold, "d4", "on", seed, frames, "off"))
            scores.append(path)
        off = tmp_path / ("d4_%s_off.json" % fold)
        _write_score(off, _score_doc(fold, "d4", "off", 17, [_frame("a.jpg", False), _frame("b.jpg", False)], "off"))
        scores.append(off)
        d1 = tmp_path / ("d1_%s.json" % fold)
        _write_score(d1, _score_doc(fold, "d1", "on", 17, [_frame("a.jpg", False), _frame("b.jpg", False)], "on"))
        scores.append(d1)
        raw = tmp_path / ("d1raw_%s.json" % fold)
        _write_score(raw, _score_doc(fold, "d1", "on", 17, [_frame("a.jpg", False), _frame("b.jpg", False)], "off"))
        scores.append(raw)

    results = tmp_path / "results"
    _result(results / "d1", "d1_rfs", 0.40)
    _result(results / "d4a", "d4", 0.40, True, "A", "d4_foldA_s17_maskon")
    _result(results / "d4b", "d4", 0.396, True, "B", "d4_foldB_s17_maskon")
    out = tmp_path / "fold.json"
    assert FA.main([
        "--scores", *[str(p) for p in scores],
        "--bootstrap", "200", "--seed", "17",
        "--results", str(results / "d1"), str(results / "d4a"), str(results / "d4b"),
        "--out", str(out),
    ]) == 0
    doc = json.loads(out.read_text(encoding="utf-8"))
    decision = doc["decision"]
    assert decision["bdd_guard"] is True
    assert decision["accept"] is True
    assert decision["mask_on_ci_above_zero"] == {"A": True, "B": True}
    assert decision["mask_ablation_pass"] is True
    assert decision["paired_d4_minus_d1raw"]["A"]["ci95"][0] > 0
    group = next(g for g in doc["groups"] if g["model"] == "d4" and g["fold"] == "A" and g["mask"] == "on")
    assert group["seeds"] == [17, 29]
    assert group["ap_seed_std"] > 0
    assert set(group["per_class_ap"]) == {"pedestrian", "rider", "motorcycle", "bicycle", "car"}
    assert group["ap_by_source"]["A73"] is not None
    assert group["ap_by_source"]["dashcam"] is not None

    low = tmp_path / "low"
    _result(low, "d4", 0.39, True, "A", "d4_foldA_s17_maskon")
    out2 = tmp_path / "fold_low.json"
    assert FA.main([
        "--scores", *[str(p) for p in scores],
        "--bootstrap", "50", "--seed", "17",
        "--results", str(results / "d1"), str(low), str(results / "d4b"),
        "--out", str(out2),
    ]) == 0
    low_doc = json.loads(out2.read_text(encoding="utf-8"))
    assert low_doc["decision"]["bdd_guard"] is False
    assert low_doc["decision"]["accept"] is False
    assert low_doc["decision"]["mask_on_ci_above_zero"]["A"] is True


def test_remap_baseline_changes_pedestrian_inside_motorcycle(tmp_path):
    ped = [12, 12, 38, 70]
    moto = [10, 40, 50, 100]
    rider_cl = _cluster([10, 10, 40, 80], "rider", {"m": _member("pedestrian", ped, 0.9)})
    moto_cl = _cluster(moto, "motorcycle", {"m": _member("motorcycle", moto, 0.8)})
    _jsonl(tmp_path / "union.jsonl", [{"frame_file": "f.jpg", "clusters": [rider_cl, moto_cl]}])
    review = {"schema": "a73-eval-review-v1", "items": {"f.jpg": _done(["correct", "correct"])}}
    (tmp_path / "review.json").write_text(json.dumps(review), encoding="utf-8", newline="\n")
    out = tmp_path / "remap_baseline_v1.json"
    assert RB.main([
        "--union", str(tmp_path / "union.jsonl"), "--reviews", str(tmp_path / "review.json"), "--out", str(out),
    ]) == 0
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["schema"] == "remap-baseline-v1"
    assert len(doc["input_sha256"]["union"]) == 64
    assert doc["remapped_counts"]["m"]["pedestrian_to_rider"] == 1
    model = doc["models"]["m"]
    assert model["as_is"]["precision"] == 0.5
    assert model["remap"]["precision"] == 1.0
    assert model["as_is"]["class_agnostic_precision"] == 1.0
    assert model["remap"]["vru_precision"] == 1.0
    assert model["as_is"]["vru_recall_pool_only"] < model["remap"]["vru_recall_pool_only"]


def test_unjudged_union_ids_apply_to_both_runs(tmp_path):
    a_root = tmp_path / "A"
    _write_jpg(a_root / "s" / "f0.jpg")
    box_a = [50, 50, 90, 90]
    box_b = [52, 52, 92, 92]
    absent = [150, 150, 180, 180]
    d4_path = tmp_path / "run_d4.jsonl"
    d1_path = tmp_path / "run_d1.jsonl"
    _jsonl(d4_path, [{"frame_file": "s/f0.jpg", "xyxy": box_a, "label": "car", "conf": 0.4}])
    _jsonl(d1_path, [{"frame_file": "s/f0.jpg", "xyxy": box_b, "label": "car", "conf": 0.35}])
    bare = tmp_path / "stemcheck.jsonl"
    assert ER._parse_unjudged_spec("alpha=" + str(d4_path)) == ("alpha", d4_path)
    assert ER._parse_unjudged_spec(str(bare)) == ("stemcheck", bare)

    out = tmp_path / "page.html"
    assert ER.main([
        "html-unjudged",
        "--unjudged", "d4=" + str(d4_path), "d1=" + str(d1_path),
        "--a-root", str(a_root), "--out", str(out), "--page-label", "uj_A",
    ]) == 0
    page = out.read_text(encoding="utf-8")
    assert page.count('class="card"') == 1
    assert page.count("<select") == 1
    assert 'data-uj-id="s/f0.jpg#0"' in page
    assert "uj_ids" in page

    union_path = Path(str(out) + ".union.jsonl")
    rows = [json.loads(line) for line in union_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 1 and rows[0]["frame_file"] == "s/f0.jpg"
    assert len(rows[0]["clusters"]) == 1
    cluster = rows[0]["clusters"][0]
    assert cluster["uj_id"] == "s/f0.jpg#0"
    assert set(cluster) == {"uj_id", "label", "xyxy", "members"}
    assert set(cluster["members"]) == {"d4", "d1"}
    assert cluster["members"]["d4"]["xyxy"] == box_a
    assert cluster["members"]["d1"]["xyxy"] == box_b

    car = [0, 0, 10, 10]
    main_union = [{"frame_file": "s/f0.jpg", "source": "A73", "clusters": [_cluster(car, "car")]}]
    reviews = {"s/f0.jpg": _done(["correct"])}
    done_item = _done(["correct"])
    done_item["uj_ids"] = ["s/f0.jpg#0"]
    not_done = {
        "boxes": ["false_positive"],
        "van": [False],
        "missed_n": 0,
        "note": "",
        "done": False,
        "uj_ids": ["s/f0.jpg#0"],
    }
    (tmp_path / "uj_done.json").write_text(
        json.dumps({"schema": "a73-eval-review-v1", "page": 0, "items": {"s/f0.jpg": done_item}}),
        encoding="utf-8", newline="\n",
    )
    (tmp_path / "uj_late.json").write_text(
        json.dumps({"schema": "a73-eval-review-v1", "page": 0, "items": {"s/f0.jpg": not_done}}),
        encoding="utf-8", newline="\n",
    )

    def score(model, boxes, dest):
        dest.mkdir(parents=True, exist_ok=True)
        _jsonl(dest / "union.jsonl", main_union)
        (dest / "review.json").write_text(json.dumps(_review(reviews)), encoding="utf-8", newline="\n")
        _jsonl(dest / "preds.jsonl", [_pred("s/f0.jpg", boxes, model=model)])
        scored = dest / "score.json"
        assert ER.main([
            "score-model",
            "--union", str(dest / "union.jsonl"),
            "--reviews", str(dest / "review.json"),
            "--preds", str(dest / "preds.jsonl"),
            "--model", model,
            "--out", str(scored),
            "--unjudged-union", str(union_path),
            "--unjudged-reviews", str(tmp_path / "uj_done.json"), str(tmp_path / "uj_late.json"),
            "--run-name", model,
        ]) == 0
        return json.loads(scored.read_text(encoding="utf-8"))

    d4 = score("d4", [_member("car", car, 0.9), _member("car", box_a, 0.4), _member("bus", absent, 0.2)], tmp_path / "sd4")
    d1 = score("d1", [_member("car", car, 0.9), _member("car", box_b, 0.35)], tmp_path / "sd1")
    assert d4["tp"] == 2 and d4["fp"] == 0 and d4["unjudged"] == 1
    assert d1["tp"] == 2 and d1["fp"] == 0 and d1["unjudged"] == 0


def test_fold_ap_refuses_pooled_score_json(tmp_path):
    pooled = tmp_path / "pooled.json"
    _write_score(pooled, {
        "schema": "a73-eval-score-v1",
        "fold": "A",
        "model": "d1",
        "mask": "on",
        "seed": 17,
        "per_frame": [_frame("f.jpg", True)],
    })
    out = tmp_path / "fold.json"
    try:
        FA.main(["--scores", str(pooled), "--bootstrap", "10", "--out", str(out)])
    except SystemExit as exc:
        message = str(exc)
    else:
        raise AssertionError("pooled score was accepted")
    assert "a73-eval-score-v1" in message
    assert "score-model" in message
    assert not out.exists()


def _uj_score(dest, model, boxes, union_rows, item, run_name):
    dest.mkdir(parents=True, exist_ok=True)
    car = [0, 0, 10, 10]
    _jsonl(dest / "union.jsonl", [{"frame_file": "f.jpg", "source": "A73", "clusters": [_cluster(car, "car")]}])
    (dest / "review.json").write_text(
        json.dumps(_review({"f.jpg": _done(["correct"])})), encoding="utf-8", newline="\n",
    )
    _jsonl(dest / "preds.jsonl", [_pred("f.jpg", boxes, model=model)])
    _jsonl(dest / "uj_union.jsonl", union_rows)
    (dest / "uj.json").write_text(
        json.dumps({"schema": "a73-eval-review-v1", "page": 0, "items": {"f.jpg": item}}),
        encoding="utf-8", newline="\n",
    )
    out = dest / "score.json"
    assert ER.main([
        "score-model",
        "--union", str(dest / "union.jsonl"),
        "--reviews", str(dest / "review.json"),
        "--preds", str(dest / "preds.jsonl"),
        "--model", model,
        "--out", str(out),
        "--unjudged-union", str(dest / "uj_union.jsonl"),
        "--unjudged-reviews", str(dest / "uj.json"),
        "--run-name", run_name,
    ]) == 0
    return json.loads(out.read_text(encoding="utf-8"))


def test_added_object_drops_recall_for_a_miss_and_credits_the_finder(tmp_path):
    """One union cluster is one object for every model, including one that never saw the box."""
    car = [0, 0, 10, 10]
    far = [100, 100, 140, 160]
    near = [102, 102, 142, 162]
    union_rows = [{
        "frame_file": "f.jpg",
        "clusters": [{
            "uj_id": "f.jpg#0",
            "label": "car",
            "xyxy": far,
            "members": {
                "finder": {"xyxy": far, "label": "car", "confidence": 0.4},
                "sibling": {"xyxy": near, "label": "car", "confidence": 0.35},
            },
        }],
    }]
    item = _done(["correct"])
    item["uj_ids"] = ["f.jpg#0"]
    item["drawn"] = []
    base = _score(
        tmp_path / "base",
        [{"frame_file": "f.jpg", "source": "A73", "clusters": [_cluster(car, "car")]}],
        {"f.jpg": _done(["correct"])},
        [_pred("f.jpg", [_member("car", car, 0.9)], model="d1")],
        model="d1",
    )
    assert base["recall"] == 1
    assert base["added_objects"] == 0
    finder = _uj_score(
        tmp_path / "finder", "finder",
        [_member("car", car, 0.9), _member("car", far, 0.4)],
        union_rows, item, "finder",
    )
    sibling = _uj_score(
        tmp_path / "sibling", "sibling",
        [_member("car", car, 0.9), _member("car", near, 0.35)],
        union_rows, item, "sibling",
    )
    missed = _uj_score(
        tmp_path / "d1", "d1",
        [_member("car", car, 0.9)],
        union_rows, item, "d1",
    )
    assert finder["added_objects"] == sibling["added_objects"] == missed["added_objects"] == 1
    assert finder["tp"] == 2 and finder["pooled_object_count"] == 2 and finder["recall"] == 1
    assert sibling["tp"] == 2 and sibling["recall"] == 1
    assert missed["tp"] == 1 and missed["pooled_object_count"] == 2
    assert missed["recall"] == 0.5
    assert missed["recall"] < base["recall"]


def test_wrong_class_and_drawn_boxes_are_added_objects(tmp_path):
    far = [100, 100, 140, 160]
    drawn = [200, 200, 230, 250]
    overlap = [100, 100, 140, 160]
    union_rows = [{
        "frame_file": "f.jpg",
        "clusters": [{
            "uj_id": "f.jpg#0",
            "label": "car",
            "xyxy": far,
            "members": {"finder": {"xyxy": far, "label": "car", "confidence": 0.4}},
        }],
    }]
    item = _done(["wrong_class:truck"])
    item["uj_ids"] = ["f.jpg#0"]
    item["drawn"] = [
        {"xyxy": overlap, "label": "truck", "van": False},
        {"xyxy": drawn, "label": "motorcycle", "van": False},
    ]
    hit = _uj_score(
        tmp_path / "hit", "finder",
        [_member("car", [0, 0, 10, 10], 0.9), _member("truck", far, 0.4), _member("motorcycle", drawn, 0.3)],
        union_rows, item, "finder",
    )
    miss = _uj_score(
        tmp_path / "miss", "d1",
        [_member("car", [0, 0, 10, 10], 0.9)],
        union_rows, item, "d1",
    )
    # overlapping drawn box is the same object as the wrong_class cluster; the other drawn box is new
    assert hit["added_objects"] == 2
    assert hit["tp"] == 3 and hit["recall"] == 1
    assert miss["added_objects"] == 2 and miss["tp"] == 1 and miss["recall"] == 1 / 3


def test_false_positive_verdict_is_fp_only_for_the_run_that_produced_it(tmp_path):
    far = [100, 100, 140, 160]
    union_rows = [{
        "frame_file": "f.jpg",
        "clusters": [{
            "uj_id": "f.jpg#0",
            "label": "car",
            "xyxy": far,
            "members": {
                "finder": {"xyxy": far, "label": "car", "confidence": 0.4},
                "sibling": {"xyxy": far, "label": "bus", "confidence": 0.3},
            },
        }],
    }]
    item = _done(["false_positive"])
    item["uj_ids"] = ["f.jpg#0"]
    item["drawn"] = []
    finder = _uj_score(
        tmp_path / "finder", "finder",
        [_member("car", [0, 0, 10, 10], 0.9), _member("car", far, 0.4)],
        union_rows, item, "finder",
    )
    other = _uj_score(
        tmp_path / "d1", "d1",
        [_member("car", [0, 0, 10, 10], 0.9), _member("car", far, 0.4)],
        union_rows, item, "d1",
    )
    assert finder["added_objects"] == 0 and finder["fp"] == 1 and finder["tp"] == 1
    assert finder["pooled_object_count"] == 1 and finder["recall"] == 1
    assert other["added_objects"] == 0 and other["fp"] == 0 and other["unjudged"] == 1


def test_fold_b_only_pending_fold_a_uses_remap_on_and_same_settings_bdd(tmp_path):
    good = [_frame("a.jpg", True), _frame("b.jpg", True)]
    bad = [_frame("a.jpg", False), _frame("b.jpg", False)]
    scores = []
    for seed in (17, 29, 43):
        path = tmp_path / ("d4_on_%s.json" % seed)
        _write_score(path, _score_doc("B", "d4", "on", seed, good, "on"))
        scores.append(path)
        raw = tmp_path / ("d4_raw_%s.json" % seed)
        _write_score(raw, _score_doc("B", "d4", "on", seed, bad, "off"))
        scores.append(raw)
    off = tmp_path / "d4_maskoff.json"
    _write_score(off, _score_doc("B", "d4", "off", 17, bad, "on"))
    scores.append(off)
    d1 = tmp_path / "d1.json"
    _write_score(d1, _score_doc("B", "d1", "on", 0, bad, "on"))
    scores.append(d1)
    bdd = tmp_path / "d1_bdd.json"
    bdd.write_text(json.dumps({"mAP50_95": 0.3332}), encoding="utf-8", newline="\n")
    results = tmp_path / "d4"
    _result(results, "d4", 0.40, True, "A", "d4_foldA_s17_maskon")
    out = tmp_path / "fold.json"
    assert FA.main([
        "--scores", *[str(p) for p in scores],
        "--bootstrap", "200", "--seed", "17",
        "--results", str(results), str(bdd),
        "--out", str(out),
    ]) == 0
    doc = json.loads(out.read_text(encoding="utf-8"))
    decision = doc["decision"]
    assert decision["pending_fold"] == "A"
    assert decision["accept"] is False
    assert decision["bdd_guard"] is True
    assert decision["bdd_map50_95"]["d1"] == 0.3332
    paired = decision["paired_d4_minus_d1remap"]["B"]
    assert paired["ci95"][0] > 0
    assert decision["paired_mask_off_minus_d1"]["B"]["mean"] == 0
    gap = decision["paired_mask_on_minus_mask_off"]["B"]
    assert gap["ci95"][0] > 0
    assert decision["paired_d4_minus_d1remap"]["A"]["mean"] is None


def test_fold_ap_prints_remap_off_per_class_ap(tmp_path, capsys):
    bike = [_frame("a.jpg", True, label="bicycle")]
    car = [_frame("a.jpg", True, label="car")]
    off = tmp_path / "off.json"
    on = tmp_path / "on.json"
    _write_score(off, _score_doc("B", "d4", "on", 17, bike, "off"))
    _write_score(on, _score_doc("B", "d4", "on", 17, car, "on"))
    out = tmp_path / "fold.json"
    assert FA.main([
        "--scores", str(off), str(on),
        "--bootstrap", "20", "--seed", "17", "--out", str(out),
    ]) == 0
    doc = json.loads(out.read_text(encoding="utf-8"))
    off_rows = doc["per_class_ap_remap_off"]
    on_rows = doc["per_class_ap_remap_on"]
    assert len(off_rows) == 1 and off_rows[0]["per_class_ap"]["bicycle"] == 1.0
    assert len(on_rows) == 1 and on_rows[0]["per_class_ap"]["bicycle"] == 0.0
    printed = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
    report = next(item for item in printed if "per_class_ap_remap_off" in item)
    assert report["per_class_ap_remap_off"][0]["per_class_ap"]["bicycle"] == 1.0
    assert report["per_class_ap_remap_on"][0]["per_class_ap"]["bicycle"] == 0.0


def test_three_tp_of_37_truths_caps_per_class_ap(tmp_path):
    """Recall denominator is the class truth count, not the model's own true positives."""
    clusters = []
    boxes = []
    for i in range(37):
        xy = [i * 20, 0, i * 20 + 10, 10]
        clusters.append(_cluster(xy, "bicycle"))
        if i < 3:
            boxes.append(_member("bicycle", xy, 0.9 - i * 0.05))
    doc = _score(
        tmp_path,
        [{"frame_file": "f.jpg", "source": "A73", "clusters": clusters}],
        {"f.jpg": _done(["correct"] * 37)},
        [_pred("f.jpg", boxes)],
    )
    bike = doc["per_class"]["bicycle"]
    assert bike["tp"] == 3 and bike["n_truth"] == 37 and bike["fn"] == 34
    assert bike["ap"] <= 3 / 37 + 1e-12
    assert bike["per_class_ap_own_tp_scaled"] == pytest.approx(1.0)
    assert doc["per_frame"][0]["n_obj_by_class"]["bicycle"] == 37
    frames = doc["per_frame"]
    assert FA._ap(frames, "bicycle") <= 3 / 37 + 1e-12
    assert FA._ap(frames, "bicycle", own_tp_scaled=True) == pytest.approx(1.0)


def test_added_bicycle_counts_in_the_class_truth_denominator(tmp_path):
    kept = [0, 0, 10, 10]
    added = [40, 0, 50, 10]
    dest = tmp_path / "added"
    dest.mkdir()
    _jsonl(dest / "union.jsonl", [{"frame_file": "f.jpg", "source": "A73", "clusters": [_cluster(kept, "bicycle")]}])
    (dest / "review.json").write_text(
        json.dumps(_review({"f.jpg": _done(["correct"])})), encoding="utf-8", newline="\n",
    )
    _jsonl(dest / "preds.jsonl", [_pred("f.jpg", [_member("bicycle", kept, 0.9)], model="d4")])
    _jsonl(dest / "uj_union.jsonl", [{
        "frame_file": "f.jpg",
        "clusters": [{
            "uj_id": "f.jpg#0",
            "label": "bicycle",
            "xyxy": added,
            "members": {},
        }],
    }])
    item = _done(["correct"])
    item["uj_ids"] = ["f.jpg#0"]
    (dest / "uj.json").write_text(
        json.dumps({"schema": "a73-eval-review-v1", "page": 0, "items": {"f.jpg": item}}),
        encoding="utf-8", newline="\n",
    )
    out = dest / "score.json"
    assert ER.main([
        "score-model",
        "--union", str(dest / "union.jsonl"),
        "--reviews", str(dest / "review.json"),
        "--preds", str(dest / "preds.jsonl"),
        "--model", "d4",
        "--out", str(out),
        "--unjudged-union", str(dest / "uj_union.jsonl"),
        "--unjudged-reviews", str(dest / "uj.json"),
        "--run-name", "d4",
    ]) == 0
    doc = json.loads(out.read_text(encoding="utf-8"))
    bike = doc["per_class"]["bicycle"]
    assert doc["added_objects"] == 1
    assert bike["n_truth"] == 2 and bike["tp"] == 1 and bike["fn"] == 1
    assert bike["ap"] <= 0.5 + 1e-12


def test_score_model_rider_only_keeps_bicycle_label(tmp_path):
    bike = [0, 0, 20, 60]
    union = [{"frame_file": "f.jpg", "source": "A73", "clusters": [_cluster(bike, "bicycle")]}]
    reviews = {"f.jpg": _done(["correct"])}
    preds = [_pred("f.jpg", [_member("bicycle", bike, 0.8)])]
    rider_only = _score(tmp_path / "rider", union, reviews, preds, remap="rider-only")
    full = _score(tmp_path / "on", union, reviews, preds, remap="on")
    assert rider_only["per_frame"][0]["label"] == ["bicycle"] and rider_only["tp"] == 1
    assert full["per_frame"][0]["label"] == ["motorcycle"]
    assert full["per_class"]["bicycle"]["tp"] == 0
