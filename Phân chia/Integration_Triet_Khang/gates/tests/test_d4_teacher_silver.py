"""D4 teacher union and silver v3. Synthetic jsonl only; no images, torch, or GPU."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PKG / "dataset" / "a73")]

import a73_d4_pack as PACK  # noqa: E402
import a73_human_pack as HP  # noqa: E402
import a73_silver_v3 as SV  # noqa: E402
import a73_teacher_union as TU  # noqa: E402
from a73_eval_review import iou_xyxy  # noqa: E402
from a73_silver_pack import xyxy_to_yolo_line  # noqa: E402


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def _jsonl(path: Path, rows: list[dict]) -> None:
    _write(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _box(label: str, conf: float, xyxy: list[float]) -> dict:
    return {"label": label, "confidence": conf, "xyxy": [float(v) for v in xyxy]}


def _shift_for_iou(target: float) -> list[float]:
    """Second 10x10 box shifted on x so IoU with [0, 0, 10, 10] is ``target``."""
    inter = 200.0 * target / (1.0 + target)
    dx = 10.0 - inter / 10.0
    return [dx, 0.0, 10.0 + dx, 10.0]


def test_teacher_agreement_half_conf_and_label_vote(tmp_path: Path):
    agree = "pool/agree.jpg"
    rows = [{
        "frame_file": agree,
        "image_wh": [100, 80],
        "models": {
            "d1_rfs": [
                _box("car", 0.9, [0, 0, 10, 10]),
                _box("car", 0.8, [50, 50, 60, 60]),
            ],
            "ft960": [_box("car", 0.5, [0, 0, 10, 10])],
            "other": [_box("bus", 0.99, [0, 0, 10, 10])],
        },
    }]
    preds = tmp_path / "preds.jsonl"
    out = tmp_path / "teacher.jsonl"
    _jsonl(preds, [rows[0]])
    assert TU.main(["--preds", str(preds), "--models", "d1_rfs", "ft960", "--iou", "0.6", "--out", str(out)]) == 0
    fused_rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    by = {row["frame_file"]: row for row in fused_rows}
    agreed = by[agree]["models"]["teacher"]
    assert by[agree]["image_wh"] == [100, 80]
    assert len(agreed) == 2
    both = next(box for box in agreed if box["n_models"] == 2)
    alone = next(box for box in agreed if box["n_models"] == 1)
    assert both["label"] == "car"
    assert both["confidence"] == pytest.approx(0.7)
    assert both["xyxy"] == pytest.approx([0, 0, 10, 10])
    assert alone["confidence"] == pytest.approx(0.4)
    assert alone["xyxy"] == pytest.approx([50, 50, 60, 60])
    voted = TU.cluster_frame(
        [
            {"model": "d1_rfs", "label": "car", "confidence": 0.4, "xyxy": [1, 1, 11, 11]},
            {"model": "ft960", "label": "car", "confidence": 0.4, "xyxy": [1, 1, 11, 11]},
            {"model": "extra", "label": "truck", "confidence": 0.7, "xyxy": [1, 1, 11, 11]},
        ],
        0.6,
        3,
    )
    assert len(voted) == 1 and voted[0]["label"] == "car" and voted[0]["n_models"] == 3
    assert voted[0]["confidence"] == pytest.approx(0.5)
    meta = json.loads(Path(str(out) + ".meta.json").read_text(encoding="utf-8"))
    assert meta["inputs_sha256"]["preds"] == _sha(preds)
    assert meta["args"]["models"] == ["d1_rfs", "ft960"]
    assert meta["args"]["iou"] == 0.6
    assert meta["counts"]["frames"] == 1
    assert meta["counts"]["input_boxes"] == 3
    assert meta["counts"]["teacher_boxes"] == 2
    with pytest.raises(SystemExit):
        TU.main(["--preds", str(preds), "--models", "d1_rfs", "ft960", "--out", str(out)])


def test_teacher_iou_merges_at_0_61_and_not_at_0_59():
    low = _shift_for_iou(0.59)
    high = _shift_for_iou(0.61)
    base = [0.0, 0.0, 10.0, 10.0]
    assert iou_xyxy(base, low) == pytest.approx(0.59, abs=1e-9)
    assert iou_xyxy(base, high) == pytest.approx(0.61, abs=1e-9)
    separate = TU.cluster_frame(
        [
            {"model": "d1_rfs", "label": "car", "confidence": 0.8, "xyxy": base},
            {"model": "ft960", "label": "car", "confidence": 0.8, "xyxy": low},
        ],
        0.6,
        2,
    )
    merged = TU.cluster_frame(
        [
            {"model": "d1_rfs", "label": "car", "confidence": 0.8, "xyxy": base},
            {"model": "ft960", "label": "car", "confidence": 0.8, "xyxy": high},
        ],
        0.6,
        2,
    )
    assert len(separate) == 2
    assert all(box["confidence"] == pytest.approx(0.4) for box in separate)
    assert len(merged) == 1
    assert merged[0]["confidence"] == pytest.approx(0.8)
    assert merged[0]["n_models"] == 2


def _obj(frame_file: str, source: str, split: str, session: str, video_ms, wh=None) -> dict:
    row = {
        "frame_file": frame_file,
        "source": source,
        "split": split,
        "session": session,
        "video_ms": video_ms,
        "image_wh": wh or [100, 100],
    }
    return row


def _teacher(frame_file: str, boxes: list[dict], wh=None) -> dict:
    return {"frame_file": frame_file, "image_wh": wh or [100, 100], "models": {"teacher": boxes}}


def test_silver_rules_thresholds_guard_and_session_group(tmp_path: Path):
    rider51 = "rules/rider51.jpg"
    rider49 = "rules/rider49.jpg"
    bike40 = "rules/bike40.jpg"
    bike39 = "rules/bike39.jpg"
    bands = "rules/bands.jpg"
    near = "G/near.jpg"
    far = "G/far.jpg"
    dash_near = "dashcam_frames/VID_100_0001.jpg"
    a73 = "20261020_153000/0001.jpg"
    d3 = "dashcam_frames/VID_3_0001.jpg"
    d8 = "dashcam_frames/VID_8_0001.jpg"
    objects = [
        _obj(rider51, "A73", "pool", "rules", 0),
        _obj(rider49, "A73", "pool", "rules", 1),
        _obj(bike40, "A73", "pool", "rules", 2),
        _obj(bike39, "A73", "pool", "rules", 3),
        _obj(bands, "A73", "pool", "rules", 4),
        _obj("G/eval.jpg", "A73", "eval", "G", 0),
        _obj(near, "A73", "pool", "G", 1000),
        _obj(far, "A73", "pool", "G", 200000),
        _obj(dash_near, "dashcam", "pool", "G", 1000),
        _obj(a73, "A73", "pool", "20261020_153000", 0),
        _obj(d3, "dashcam", "pool", "dash", 0),
        _obj(d8, "dashcam", "pool", "dash", 1),
        _obj("other/train.jpg", "A73", "train", "other", 0),
    ]
    car = _box("car", 0.95, [0, 0, 10, 10])
    teacher = [
        _teacher(rider51, [_box("pedestrian", 0.9, [0, 0, 100, 100]), _box("motorcycle", 0.9, [0, 0, 51, 100])]),
        _teacher(rider49, [_box("pedestrian", 0.9, [0, 0, 100, 100]), _box("motorcycle", 0.9, [0, 0, 49, 100])]),
        _teacher(bike40, [_box("bicycle", 0.8, [0, 0, 20, 40])]),
        _teacher(bike39, [_box("bicycle", 0.8, [0, 0, 20, 39])]),
        _teacher(bands, [
            _box("car", 0.4, [0, 0, 10, 10]),
            _box("car", 0.39, [10, 0, 20, 10]),
            _box("car", 0.09, [20, 0, 30, 10]),
            _box("car", 0.10, [30, 0, 40, 10]),
            _box("pedestrian", 0.3, [0, 20, 10, 30]),
            _box("pedestrian", 0.29, [10, 20, 20, 30]),
            _box("traffic light", 0.5, [0, 40, 10, 50]),
            _box("traffic light", 0.49, [10, 40, 20, 50]),
            _box("bus", 0.4, [0, 60, 10, 70]),
            _box("truck", 0.39, [10, 60, 20, 70]),
        ]),
        _teacher(near, [car]),
        _teacher(far, [car]),
        _teacher(dash_near, [car]),
        _teacher(a73, [car]),
        _teacher(d3, [car]),
        _teacher(d8, [car]),
    ]
    obj_path = tmp_path / "objects.jsonl"
    teacher_path = tmp_path / "teacher.jsonl"
    _jsonl(obj_path, objects)
    _jsonl(teacher_path, teacher)
    out = tmp_path / "S3"
    # --folds / --human-frames are required (fail closed against leakage); empty ones here: this test checks rules only
    folds_path = tmp_path / "folds.json"
    folds_path.write_text(json.dumps({"A": [], "B": []}), encoding="utf-8")
    hframes_path = tmp_path / "frames.json"
    hframes_path.write_text(json.dumps({"frames": {}}), encoding="utf-8")
    assert SV.main([
        "--a-root", str(tmp_path / "A"),
        "--objects", str(obj_path),
        "--teacher", str(teacher_path),
        "--guard-seconds", "60",
        "--folds", str(folds_path),
        "--human-frames", str(hframes_path),
        "--out", str(out),
    ]) == 0

    def classes(frame_file: str) -> list[str]:
        stem = SV.frame_stem(frame_file)
        text = (out / "labels" / (stem + ".txt")).read_text(encoding="utf-8")
        return [line.split()[0] for line in text.splitlines() if line.strip()]

    assert classes(rider51) == ["1", "6"]
    assert classes(rider49) == ["0", "6"]
    assert classes(bike40) == ["6"]
    assert classes(bike39) == ["7"]
    assert classes(bands) == ["2", "0", "8", "4"]
    ignore = json.loads((out / "ignore" / (SV.frame_stem(bands) + ".json")).read_text(encoding="utf-8"))
    assert len(ignore) == 5
    assert ignore[0] == [10, 0, 20, 10]
    assert [30, 0, 40, 10] in ignore
    assert SV.xyxy_to_yolo_line(2, 0, 0, 10, 10, 100, 100) == (out / "labels" / (SV.frame_stem(bands) + ".txt")).read_text(encoding="utf-8").splitlines()[0]
    assert xyxy_to_yolo_line(2, 0, 0, 10, 10, 100, 100) == (out / "labels" / (SV.frame_stem(bands) + ".txt")).read_text(encoding="utf-8").splitlines()[0]

    frames = json.loads((out / "frames.json").read_text(encoding="utf-8"))
    by = {row["frame_file"]: row for row in frames}
    assert near not in by
    assert far in by and dash_near in by
    assert by[bands]["n_labels"] == 4 and by[bands]["n_ignore"] == 5
    assert by[a73]["session_group"] == "20261020_153000"
    assert by[d3]["session_group"] == by[d8]["session_group"] == "dash:3-8"
    assert by[dash_near]["session_group"] == "dash:100-100"
    assert by[a73]["stem"] == SV.frame_stem(a73)
    listed = (out / "frames.txt").read_text(encoding="utf-8").splitlines()
    assert near not in listed and far in listed and "other/train.jpg" not in listed

    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["rule_hits"] == {"pedestrian_to_rider": 1, "bicycle_to_motorcycle": 1}
    assert summary["ignore_count"] == 5
    assert summary["class_histogram"]["rider"] == 1
    assert summary["class_histogram"]["bicycle"] == 1
    assert summary["inputs_sha256"]["objects"] == _sha(obj_path)
    assert summary["inputs_sha256"]["teacher"] == _sha(teacher_path)
    assert summary["counts"]["excluded_by_guard"] == 1
    assert summary["counts"]["skipped_not_pool"] == 2

    union = [
        {"frame_file": a73, "image_wh": [100, 100], "clusters": [{"rep_xyxy": [0, 0, 10, 10], "label": "car", "max_conf": 0.9, "members": {}}]},
        {"frame_file": d3, "image_wh": [100, 100], "clusters": [{"rep_xyxy": [0, 0, 10, 10], "label": "car", "max_conf": 0.9, "members": {}}]},
        {"frame_file": d8, "image_wh": [100, 100], "clusters": [{"rep_xyxy": [0, 0, 10, 10], "label": "car", "max_conf": 0.9, "members": {}}]},
    ]
    union_path = tmp_path / "union.jsonl"
    human_objects = tmp_path / "hobj.jsonl"
    review = tmp_path / "review.json"
    _jsonl(union_path, union)
    _jsonl(human_objects, [
        {"frame_file": a73, "source": "A73", "boxes": []},
        {"frame_file": d3, "source": "dashcam", "boxes": []},
        {"frame_file": d8, "source": "dashcam", "boxes": []},
    ])
    _write(review, json.dumps({"items": {
        a73: {"boxes": ["correct"], "van": [False], "missed_n": 0, "note": "", "done": True},
        d3: {"boxes": ["correct"], "van": [False], "missed_n": 0, "note": "", "done": True},
        d8: {"boxes": ["correct"], "van": [False], "missed_n": 0, "note": "", "done": True},
    }}) + "\n")
    human_out = tmp_path / "H1"
    assert HP.main([
        "--union", str(union_path),
        "--review", str(review),
        "--objects", str(human_objects),
        "--seed", "17",
        "--out-dir", str(human_out),
    ]) == 0
    human_frames = json.loads((human_out / "frames.json").read_text(encoding="utf-8"))["frames"]
    for frame_file in (a73, d3, d8):
        assert by[frame_file]["session_group"] == human_frames[frame_file]["group"]

    with pytest.raises(SystemExit):
        SV.main([
            "--a-root", str(tmp_path / "A"),
            "--objects", str(obj_path),
            "--teacher", str(teacher_path),
            "--out", str(out),
        ])


def test_silver_excludes_temporal_neighbours(tmp_path: Path):
    """A pool frame seconds after the next session, or one video over, must not train against that fold."""
    eval_session = "20261020_120000"
    next_session = "20261020_122000"
    eval_ms = 1_190_000
    eval_ff = eval_session + "/eval.jpg"
    same_ff = eval_session + "/far.jpg"
    next_ff = next_session + "/pool.jpg"
    late_ff = next_session + "/late.jpg"
    vid18 = "dashcam_frames/VID_18_0001.jpg"
    vid19 = "dashcam_frames/VID_19_0001.jpg"
    vid30 = "dashcam_frames/VID_30_0001.jpg"
    objects = [
        _obj(eval_ff, "A73", "eval", eval_session, eval_ms),
        _obj(same_ff, "A73", "pool", eval_session, 0),
        _obj(next_ff, "A73", "pool", next_session, 0),
        _obj(late_ff, "A73", "pool", next_session, 60_000),
        _obj(vid19, "dashcam", "eval", "dash", 0),
        _obj(vid18, "dashcam", "pool", "dash", 0),
        _obj(vid30, "dashcam", "pool", "dash", 0),
    ]
    folds = tmp_path / "folds.json"
    human_frames = tmp_path / "frames.json"
    _write(folds, json.dumps({"A": [eval_session], "B": []}) + "\n")
    _write(human_frames, json.dumps({"frames": {
        eval_ff: {"fold": "A", "group": eval_session},
        vid19: {"fold": "A", "group": "dash:19-19"},
    }}) + "\n")
    obj_path = tmp_path / "objects.jsonl"
    teacher_path = tmp_path / "teacher.jsonl"
    _jsonl(obj_path, objects)
    _jsonl(teacher_path, [])
    out = tmp_path / "S3"
    assert SV.main([
        "--a-root", str(tmp_path / "A"),
        "--objects", str(obj_path),
        "--teacher", str(teacher_path),
        "--folds", str(folds),
        "--human-frames", str(human_frames),
        "--guard-seconds", "60",
        "--out", str(out),
    ]) == 0
    frames = json.loads((out / "frames.json").read_text(encoding="utf-8"))
    by = {row["frame_file"]: row for row in frames}
    assert next_ff in by and same_ff in by and late_ff in by
    assert vid18 in by and vid30 in by and eval_ff not in by
    eval_abs = SV.start_of_session_from_name(eval_session) + eval_ms
    assert by[next_ff]["abs_ms"] - eval_abs == 10_000
    assert by[next_ff]["embargo_near"] is False
    assert by[next_ff]["eval_near"] == ["A"]
    assert by[next_ff]["excluded_from_folds"] == ["B"]
    assert by[same_ff]["eval_near"] == ["A"]
    assert by[same_ff]["excluded_from_folds"] == ["B"]
    assert by[same_ff]["abs_ms"] == SV.start_of_session_from_name(eval_session)
    assert by[late_ff]["abs_ms"] - eval_abs == 70_000
    assert by[late_ff]["eval_near"] == []
    assert by[late_ff]["excluded_from_folds"] == []
    assert by[vid18]["vid"] == 18
    assert by[vid18]["eval_near"] == ["A"]
    assert by[vid18]["excluded_from_folds"] == ["B"]
    assert by[vid30]["vid"] == 30
    assert by[vid30]["eval_near"] == []
    assert by[vid30]["excluded_from_folds"] == []
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["counts"]["excluded_by_guard"] == 0
    assert summary["counts"]["excluded_by_embargo_near"] == 0
    assert summary["counts"]["eval_near"] == 3
    index = {
        "human": [{"stem": "hA", "fold": "A"}, {"stem": "hB", "fold": "B"}],
        "silver": [
            {"stem": row["stem"], "excluded_from_folds": row["excluded_from_folds"]}
            for row in frames
        ],
    }
    _, train_b = PACK.train_items(index, "B", False)
    _, train_a = PACK.train_items(index, "A", False)
    assert by[next_ff]["stem"] not in train_b
    assert by[vid18]["stem"] not in train_b
    assert by[vid30]["stem"] in train_b and by[vid30]["stem"] in train_a
    assert by[next_ff]["stem"] in train_a and by[vid18]["stem"] in train_a

    embargo = "dashcam_frames/VID_20_0001.jpg"
    obj2 = tmp_path / "objects2.jsonl"
    _jsonl(obj2, [
        _obj(embargo, "dashcam", "embargo", "dash", 0),
        _obj(vid18, "dashcam", "pool", "dash", 0),
        _obj(vid30, "dashcam", "pool", "dash", 0),
    ])
    out2 = tmp_path / "S3b"
    assert SV.main([
        "--a-root", str(tmp_path / "A"),
        "--objects", str(obj2),
        "--teacher", str(teacher_path),
        "--folds", str(folds),
        "--human-frames", str(human_frames),
        "--guard-seconds", "60",
        "--out", str(out2),
    ]) == 0
    frames2 = json.loads((out2 / "frames.json").read_text(encoding="utf-8"))
    kept = {row["frame_file"] for row in frames2}
    assert vid18 not in kept and vid30 in kept
    summary2 = json.loads((out2 / "summary.json").read_text(encoding="utf-8"))
    assert summary2["counts"]["excluded_by_embargo_near"] == 1
    assert summary2["counts"]["excluded_by_guard"] == 0


def test_contained_fraction_boundary():
    inner = [0, 0, 100, 100]
    assert SV.contained_fraction(inner, [0, 0, 51, 100]) == pytest.approx(0.51)
    assert SV.contained_fraction(inner, [0, 0, 49, 100]) == pytest.approx(0.49)
    kept, hits = SV.apply_vn_rules([
        _box("pedestrian", 0.9, inner),
        _box("bicycle", 0.9, [0, 0, 49, 100]),
    ])
    assert hits["pedestrian_to_rider"] == 0
    assert kept[0]["label"] == "pedestrian"
    moved, hits2 = SV.apply_vn_rules([
        _box("pedestrian", 0.9, inner),
        _box("bicycle", 0.9, [0, 0, 51, 100]),
    ])
    assert hits2["pedestrian_to_rider"] == 1
    assert moved[0]["label"] == "rider"
    assert SV.box_fate(0.10, "car") == "ignore"
    assert SV.box_fate(0.4, "car") == "label"
    assert SV.box_fate(0.099, "car") == "drop"
    assert SV.box_fate(0.49, "traffic sign") == "ignore"
    assert SV.box_fate(0.5, "traffic sign") == "label"


def test_bicycle_policy_ignore_never_labels_or_drops_bicycle(tmp_path: Path):
    frame = "pool/bike.jpg"
    obj_path = tmp_path / "objects.jsonl"
    teacher_path = tmp_path / "teacher.jsonl"
    _jsonl(obj_path, [_obj(frame, "A73", "pool", "pool", 0)])
    _jsonl(teacher_path, [_teacher(frame, [
        _box("pedestrian", 0.9, [0, 0, 20, 20]),
        _box("bicycle", 0.8, [0, 0, 40, 80]),
        _box("bicycle", 0.01, [50, 0, 60, 5]),
    ])])
    folds_path = tmp_path / "folds.json"
    hframes_path = tmp_path / "frames.json"
    _write(folds_path, json.dumps({"A": [], "B": []}))
    _write(hframes_path, json.dumps({"frames": {}}))
    out = tmp_path / "silver"
    assert SV.main([
        "--a-root", str(tmp_path / "A"),
        "--objects", str(obj_path),
        "--teacher", str(teacher_path),
        "--folds", str(folds_path),
        "--human-frames", str(hframes_path),
        "--bicycle-policy", "ignore",
        "--out", str(out),
    ]) == 0
    stem = SV.frame_stem(frame)
    labels = [line.split()[0] for line in (out / "labels" / (stem + ".txt")).read_text(encoding="utf-8").splitlines() if line.strip()]
    assert labels == ["1"]
    ignore = json.loads((out / "ignore" / (stem + ".json")).read_text(encoding="utf-8"))
    assert [0.0, 0.0, 40.0, 80.0] in ignore
    assert [50.0, 0.0, 60.0, 5.0] in ignore
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["rule_hits"] == {"pedestrian_to_rider": 1, "bicycle_to_motorcycle": 0}
    assert "bicycle" not in summary["class_histogram"]
    assert summary["counts"]["dropped_boxes"] == 0
    assert summary["counts"]["ignore_boxes"] == 2
    assert summary["args"]["bicycle_policy"] == "ignore"
