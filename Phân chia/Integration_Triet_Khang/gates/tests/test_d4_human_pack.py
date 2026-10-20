"""Task D4: human label pack + session-disjoint 2-fold split. Synthetic inputs only."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PKG / "dataset" / "a73")]

import a73_human_pack as HP  # noqa: E402


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")


def _jsonl(path: Path, rows: list[dict]) -> None:
    _write(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def _cl(xyxy: list[float], label: str, conf: float) -> dict:
    return {
        "rep_xyxy": [float(v) for v in xyxy],
        "label": label,
        "max_conf": conf,
        "members": {
            "m": {"label": label, "confidence": conf, "xyxy": [float(v) for v in xyxy]},
        },
    }


def _item(boxes: list[str], van: list[bool] | None = None, missed: int = 0, done: bool = True) -> dict:
    if van is None:
        van = [False] * len(boxes)
    return {"boxes": boxes, "van": van, "missed_n": missed, "note": "", "done": done}


def _obj(ff: str, source: str) -> dict:
    return {"frame_file": ff, "source": source, "boxes": []}


def _run(tmp_path: Path, name: str, union: list[dict], objects: list[dict],
         reviews: list[dict], seed: int = 17, proposals: list[dict] | None = None,
         proposals_review: dict | None = None) -> tuple[Path, list[Path]]:
    union_path = tmp_path / f"{name}_union.jsonl"
    obj_path = tmp_path / f"{name}_objects.jsonl"
    _jsonl(union_path, union)
    _jsonl(obj_path, objects)
    review_paths = []
    for i, doc in enumerate(reviews):
        rp = tmp_path / f"{name}_r{i}.json"
        _write(rp, json.dumps(doc) + "\n")
        review_paths.append(rp)
    out = tmp_path / f"{name}_out"
    argv = [
        "--union", str(union_path),
        "--review", *[str(p) for p in review_paths],
        "--objects", str(obj_path),
        "--seed", str(seed),
        "--out-dir", str(out),
    ]
    if proposals is not None:
        pp = tmp_path / f"{name}_proposals.jsonl"
        _jsonl(pp, proposals)
        pr = tmp_path / f"{name}_proposals_review.json"
        _write(pr, json.dumps(proposals_review or {"items": {}}) + "\n")
        argv.extend(["--proposals", str(pp), "--proposals-review", str(pr)])
    assert HP.main(argv) == 0
    return out, review_paths


def test_dashcam_numbers_join_when_gap_is_at_most_5():
    ids = HP.dashcam_group_ids([39, 19, 36, 27, 21])
    assert ids[19] == ids[21] == "dash:19-21"
    assert ids[27] == "dash:27-27"
    assert ids[36] == ids[39] == "dash:36-39"
    assert set(ids) == {19, 21, 27, 36, 39}
    # gap == 5 joins; gap == 6 starts a new group
    assert HP.dashcam_group_ids([1, 6]) == {1: "dash:1-6", 6: "dash:1-6"}
    assert HP.dashcam_group_ids([1, 7]) == {1: "dash:1-1", 7: "dash:7-7"}


def test_fold_share_rule_tie_seed_and_both_break_keeps_greedy():
    groups = [
        {"id": "s100", "n_frames": 100, "n_a73": 100, "n_dash": 0},
        {"id": "s90", "n_frames": 90, "n_a73": 90, "n_dash": 0},
        {"id": "dash:1-1", "n_frames": 11, "n_a73": 0, "n_dash": 11},
    ]
    # seed 17 sends the tied first group to B; the dash group would break the
    # 10pp A73 share on the smaller fold and is moved to the larger fold
    assert HP.assign_folds(groups, 17) == {"s100": "B", "s90": "A", "dash:1-1": "B"}
    assert HP.assign_folds(groups, 1) == {"s100": "A", "s90": "B", "dash:1-1": "A"}
    assert HP.assign_folds(groups, 17) == HP.assign_folds(groups, 17)

    both = [
        {"id": "m_a", "n_frames": 10, "n_a73": 10, "n_dash": 0},
        {"id": "m_b", "n_frames": 10, "n_a73": 10, "n_dash": 0},
        {"id": "z_dash", "n_frames": 10, "n_a73": 0, "n_dash": 10},
    ]
    # both folds would exceed 10pp, so the seed's greedy tie stands
    assert HP.assign_folds(both, 17) == {"m_a": "B", "m_b": "A", "z_dash": "B"}


def test_leakage_assertion_rejects_a_group_in_both_folds():
    HP.assert_no_group_leakage([
        {"group": "sA", "fold": "A"},
        {"group": "sA", "fold": "A"},
        {"group": "sB", "fold": "B"},
    ])
    with pytest.raises(AssertionError, match="both folds"):
        HP.assert_no_group_leakage([
            {"group": "sA", "fold": "A"},
            {"group": "sA", "fold": "B"},
        ])


def test_labels_verdicts_van_dedup_clip_empty_and_done_merge(tmp_path):
    known = "sA/known.jpg"
    dedup = "sA/dedup.jpg"
    van = "sA/van.jpg"
    wrong = "sA/wrong.jpg"
    empty = "sA/empty.jpg"
    clip = "sA/clip.jpg"
    union = [
        {"frame_file": known, "image_wh": [200, 100], "clusters": [_cl([10, 20, 110, 60], "car", 0.8)]},
        {"frame_file": dedup, "image_wh": [100, 100], "clusters": [
            _cl([4, 4, 44, 44], "car", 0.2),
            _cl([8, 8, 48, 48], "car", 0.99),
        ]},
        {"frame_file": van, "image_wh": [100, 100], "clusters": [_cl([10, 10, 50, 50], "bus", 0.7)]},
        {"frame_file": wrong, "image_wh": [100, 100], "clusters": [_cl([0, 50, 20, 90], "car", 0.6)]},
        {"frame_file": empty, "image_wh": [100, 100], "clusters": [
            _cl([0, 0, 10, 10], "truck", 0.4),
            _cl([20, 20, 30, 30], "car", 0.4),
        ]},
        {"frame_file": clip, "image_wh": [100, 80], "clusters": [_cl([-10, -5, 30, 25], "car", 0.5)]},
    ]
    done = {"items": {
        known: _item(["wrong_class:truck"], missed=3),
        dedup: _item(["correct", "correct"]),
        van: _item(["correct"], van=[True]),
        wrong: _item(["wrong_class:pedestrian"]),
        empty: _item(["false_positive", "duplicate"]),
        clip: _item(["correct"]),
    }}
    not_done = {"items": {
        ff: _item(["false_positive"] * len(row["clusters"]), missed=9, done=False)
        for ff, row in ((r["frame_file"], r) for r in union)
    }}
    objects = [_obj(r["frame_file"], "A73") for r in union]
    texts = []
    summaries = []
    for order_i, reviews in enumerate(((not_done, done), (done, not_done))):
        out, review_paths = _run(tmp_path, "lab%d" % order_i, union, objects, list(reviews))
        texts.append({p.name: p.read_bytes() for p in (out / "labels").iterdir()})
        summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        summaries.append(summary)
        frames = json.loads((out / "frames.json").read_text(encoding="utf-8"))
        folds = json.loads((out / "folds.json").read_text(encoding="utf-8"))
        assert summary["inputs_sha256"] == frames["inputs_sha256"] == folds["inputs_sha256"]
        assert summary["inputs_sha256"]["union"] == _sha(tmp_path / ("lab%d_union.jsonl" % order_i))
        assert summary["inputs_sha256"]["review"] == [_sha(p) for p in review_paths]
        assert summary["inputs_sha256"]["objects"] == _sha(tmp_path / ("lab%d_objects.jsonl" % order_i))
        assert summary["inputs_sha256"]["proposals"] is None
        assert summary["inputs_sha256"]["proposals_review"] is None
        assert frames["frames"][known]["missed_remaining"] == 3
        assert frames["frames"][known]["n_boxes"] == 1
        assert frames["frames"][known]["group"] == "sA"
        assert frames["frames"][known]["source"] == "A73"
        assert frames["frames"][known]["image_wh"] == [200, 100]
        assert frames["frames"][known]["fold"] == "B"  # single group, seed 17 tie -> B
        assert frames["frames"][empty]["n_boxes"] == 0
        assert summary["dedup_groups_collapsed"] == 1
        assert summary["proposals_added"] == 0
        assert summary["verdict_counts"]["wrong_class"] == 2
        assert summary["verdict_counts"]["false_positive"] == 1
        assert summary["verdict_counts"]["duplicate"] == 1
        assert summary["verdict_counts"]["correct"] == 4
        assert folds["A"] == []
        assert folds["B"] == ["sA"]
        assert folds["frame_counts"] == {"A": 0, "B": 6}
        assert folds["a73_counts"] == {"A": 0, "B": 6}
        assert folds["class_histogram"]["B"]["truck"] == 1
        assert folds["class_histogram"]["B"]["car"] == 3
        assert folds["class_histogram"]["B"]["pedestrian"] == 1
    assert texts[0] == texts[1]
    labels = texts[0]
    assert labels["sA__known.jpg.txt"] == b"3 0.300000 0.400000 0.500000 0.400000\n"
    assert labels["sA__dedup.jpg.txt"] == b"2 0.280000 0.280000 0.400000 0.400000\n"
    assert b"0.240000" not in labels["sA__dedup.jpg.txt"]
    assert labels["sA__van.jpg.txt"] == b"2 0.300000 0.300000 0.400000 0.400000\n"
    assert labels["sA__wrong.jpg.txt"] == b"0 0.100000 0.700000 0.200000 0.400000\n"
    assert labels["sA__empty.jpg.txt"] == b""
    assert labels["sA__clip.jpg.txt"] == b"2 0.150000 0.156250 0.300000 0.312500\n"


def test_missing_done_review_exits_2(tmp_path, capsys):
    union = [
        {"frame_file": "sA/ok.jpg", "image_wh": [10, 10], "clusters": [_cl([0, 0, 4, 4], "car", 0.5)]},
        {"frame_file": "sA/open.jpg", "image_wh": [10, 10], "clusters": [_cl([0, 0, 4, 4], "car", 0.5)]},
        {"frame_file": "sB/absent.jpg", "image_wh": [10, 10], "clusters": []},
    ]
    _jsonl(tmp_path / "union.jsonl", union)
    _jsonl(tmp_path / "objects.jsonl", [_obj(r["frame_file"], "A73") for r in union])
    review = {"items": {
        "sA/ok.jpg": _item(["correct"]),
        "sA/open.jpg": _item(["correct"], done=False),
    }}
    _write(tmp_path / "rev.json", json.dumps(review) + "\n")
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as ei:
        HP.main([
            "--union", str(tmp_path / "union.jsonl"),
            "--review", str(tmp_path / "rev.json"),
            "--objects", str(tmp_path / "objects.jsonl"),
            "--out-dir", str(out),
        ])
    assert ei.value.code == 2
    err = capsys.readouterr().err
    assert "sA/open.jpg" in err
    assert "sB/absent.jpg" in err
    assert "sA/ok.jpg" not in err
    assert not out.exists()


def test_dashcam_groups_on_frame_files(tmp_path):
    names = [
        "dashcam_frames/VID_019_0001.jpg",
        "dashcam_frames/VID_019_0005.jpg",
        "dashcam_frames/VID_021_0002.jpg",
        "dashcam_frames/VID_027_0001.jpg",
        "dashcam_frames/VID_036_0001.jpg",
        "dashcam_frames/VID_039_0003.jpg",
    ]
    union = [{"frame_file": ff, "image_wh": [20, 10], "clusters": []} for ff in names]
    objects = [_obj(ff, "dashcam") for ff in names]
    done = {"items": {ff: _item([]) for ff in names}}
    out, _ = _run(tmp_path, "dash", union, objects, [done])
    frames = json.loads((out / "frames.json").read_text(encoding="utf-8"))["frames"]
    assert frames[names[0]]["group"] == frames[names[1]]["group"] == frames[names[2]]["group"] == "dash:19-21"
    assert frames[names[3]]["group"] == "dash:27-27"
    assert frames[names[4]]["group"] == frames[names[5]]["group"] == "dash:36-39"
    assert (out / "labels" / "dashcam_frames__VID_027_0001.jpg.txt").read_bytes() == b""
    folds = json.loads((out / "folds.json").read_text(encoding="utf-8"))
    assert folds["a73_counts"] == {"A": 0, "B": 0}
    assert sum(folds["dashcam_counts"].values()) == 6
    assert set(folds["A"] + folds["B"]) == {"dash:19-21", "dash:27-27", "dash:36-39"}
    assert set(folds["A"]).isdisjoint(folds["B"])


def test_fold_balance_written_and_same_seed_matches(tmp_path):
    def build(seed: int, tag: str) -> dict:
        union = []
        objects = []
        items = {}
        for session, n, source in (("s100", 100, "A73"), ("s90", 90, "A73")):
            for i in range(n):
                ff = "%s/f%04d.jpg" % (session, i)
                union.append({
                    "frame_file": ff, "image_wh": [40, 20],
                    "clusters": [_cl([1, 1, 11, 11], "car", 0.5)],
                })
                objects.append(_obj(ff, source))
                items[ff] = _item(["correct"])
        for i in range(11):
            ff = "dashcam_frames/VID_001_%04d.jpg" % i
            union.append({"frame_file": ff, "image_wh": [40, 20], "clusters": [_cl([1, 1, 11, 11], "car", 0.5)]})
            objects.append(_obj(ff, "dashcam"))
            items[ff] = _item(["correct"])
        out, _ = _run(tmp_path, tag, union, objects, [{"items": items}], seed=seed)
        return json.loads((out / "folds.json").read_text(encoding="utf-8"))

    a = build(17, "fold17a")
    b = build(17, "fold17b")
    assert a["A"] == b["A"] == ["s90"]
    assert a["B"] == b["B"] == ["dash:1-1", "s100"]
    assert a["frame_counts"] == {"A": 90, "B": 111}
    assert a["a73_counts"] == {"A": 90, "B": 100}
    assert a["dashcam_counts"] == {"A": 0, "B": 11}
    assert a["class_histogram"]["A"] == {"car": 90}
    assert a["class_histogram"]["B"] == {"car": 111}
    other = build(1, "fold1")
    assert other["A"] == ["dash:1-1", "s100"]
    assert other["B"] == ["s90"]


def test_proposals_added_deduped_and_missed_from_proposals_review(tmp_path):
    host = "sA/host.jpg"
    other = "sB/other.jpg"
    union = [
        {"frame_file": host, "image_wh": [400, 200], "clusters": [_cl([10, 10, 50, 50], "car", 0.8)]},
        {"frame_file": other, "image_wh": [40, 20], "clusters": [_cl([1, 1, 9, 9], "bus", 0.4)]},
    ]
    objects = [_obj(host, "A73"), _obj(other, "A73")]
    review = {"items": {
        host: _item(["correct"], missed=4),
        other: _item(["correct"], missed=2),
    }}
    proposals = [{
        "frame_file": host,
        "image_wh": [400, 200],
        "clusters": [
            _cl([12, 12, 48, 48], "car", 0.7),
            _cl([200, 10, 280, 80], "car", 0.9),
            _cl([201, 11, 279, 79], "car", 0.3),
            _cl([300, 10, 340, 40], "truck", 0.2),
        ],
    }]
    prev = {"items": {
        host: _item(["correct", "correct", "correct", "false_positive"], missed=1),
    }}
    out, _ = _run(tmp_path, "prop", union, objects, [review], proposals=proposals, proposals_review=prev)
    lines = (out / "labels" / "sA__host.jpg.txt").read_text(encoding="utf-8").splitlines()
    assert lines == [
        "2 0.075000 0.150000 0.100000 0.200000",
        "2 0.600000 0.225000 0.200000 0.350000",
    ]
    frames = json.loads((out / "frames.json").read_text(encoding="utf-8"))["frames"]
    assert frames[host]["missed_remaining"] == 1
    assert frames[host]["n_boxes"] == 2
    assert frames[other]["missed_remaining"] == 2
    assert frames[other]["n_boxes"] == 1
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["proposals_added"] == 1
    assert summary["dedup_groups_collapsed"] == 1
    assert summary["inputs_sha256"]["proposals"] == _sha(tmp_path / "prop_proposals.jsonl")
    assert summary["inputs_sha256"]["proposals_review"] == _sha(tmp_path / "prop_proposals_review.json")
    assert summary["totals"]["frames"] == 2
    assert summary["totals"]["boxes"] == 3


def test_refuses_existing_out_dir(tmp_path):
    out = tmp_path / "already"
    out.mkdir()
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        HP.main([
            "--union", "u.jsonl",
            "--review", "r.json",
            "--objects", "o.jsonl",
            "--out-dir", str(out),
        ])


def test_drawn_boxes_added_van_to_car_and_overlap_not_duplicated(tmp_path):
    host = "sA/host.jpg"
    union = [{"frame_file": host, "image_wh": [400, 200], "clusters": [_cl([10, 10, 50, 50], "car", 0.8)]}]
    objects = [_obj(host, "A73")]
    review = {"items": {host: _item(["correct"], missed=3)}}
    proposals = [{"frame_file": host, "image_wh": [400, 200], "clusters": [_cl([200, 10, 280, 80], "car", 0.9)]}]
    prev_item = _item(["correct"], missed=0)
    prev_item["drawn"] = [
        {"xyxy": [100, 100, 140, 180], "label": "motorcycle", "van": False},  # new object -> added
        {"xyxy": [300, 20, 380, 100], "label": "bus", "van": True},           # van tick -> car
        {"xyxy": [11, 11, 49, 49], "label": "car", "van": False},             # same object as the reviewed car
    ]
    out, _ = _run(tmp_path, "drawn", union, objects, [review], proposals=proposals,
                  proposals_review={"items": {host: prev_item}})
    lines = (out / "labels" / "sA__host.jpg.txt").read_text(encoding="utf-8").splitlines()
    assert sorted(lines) == sorted([
        "2 0.075000 0.150000 0.100000 0.200000",
        "2 0.600000 0.225000 0.200000 0.350000",
        "6 0.300000 0.700000 0.100000 0.400000",
        "2 0.850000 0.300000 0.200000 0.400000",
    ])
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["drawn_added"] == 2 and summary["proposals_added"] == 1
    frames = json.loads((out / "frames.json").read_text(encoding="utf-8"))["frames"]
    assert frames[host]["missed_remaining"] == 0


def test_drawn_boxes_added_van_to_car_and_overlap_not_duplicated(tmp_path):
    host = "sA/host.jpg"
    union = [{"frame_file": host, "image_wh": [400, 200], "clusters": [_cl([10, 10, 50, 50], "car", 0.8)]}]
    objects = [_obj(host, "A73")]
    review = {"items": {host: _item(["correct"], missed=3)}}
    proposals = [{"frame_file": host, "image_wh": [400, 200], "clusters": [_cl([200, 10, 280, 80], "car", 0.9)]}]
    prev_item = _item(["correct"], missed=0)
    prev_item["drawn"] = [
        {"xyxy": [100, 100, 140, 180], "label": "motorcycle", "van": False},  # new object -> added
        {"xyxy": [300, 20, 380, 100], "label": "bus", "van": True},           # van tick -> car
        {"xyxy": [11, 11, 49, 49], "label": "car", "van": False},             # same object as the reviewed car
    ]
    out, _ = _run(tmp_path, "drawn", union, objects, [review], proposals=proposals,
                  proposals_review={"items": {host: prev_item}})
    lines = (out / "labels" / "sA__host.jpg.txt").read_text(encoding="utf-8").splitlines()
    assert sorted(lines) == sorted([
        "2 0.075000 0.150000 0.100000 0.200000",
        "2 0.600000 0.225000 0.200000 0.350000",
        "6 0.300000 0.700000 0.100000 0.400000",
        "2 0.850000 0.300000 0.200000 0.400000",
    ])
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["drawn_added"] == 2 and summary["proposals_added"] == 1
    frames = json.loads((out / "frames.json").read_text(encoding="utf-8"))["frames"]
    assert frames[host]["missed_remaining"] == 0
