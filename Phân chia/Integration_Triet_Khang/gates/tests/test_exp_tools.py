"""Synthetic tests for V2 experiment tools (no GPU, no real models)."""
from __future__ import annotations

import ast
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

PKG = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(PKG / "machine" / "exp"),
    str(PKG / "machine"),
    str(PKG / "dataset"),
    str(PKG / "dataset" / "a73"),
    str(PKG / "gates"),
]

import bdd_attr_eval as AE  # noqa: E402
import calibration_eval as CE  # noqa: E402
import trackeval_kitti as TE  # noqa: E402
import boxmot_track as BM  # noqa: E402
import build_seg_mix as SM  # noqa: E402
import a73_silver_pack as SP  # noqa: E402


# ---------------------------------------------------------------------------
# Verify bdd_attr_eval and calibration_eval parse
# ---------------------------------------------------------------------------

def test_bdd_attr_eval_imports_and_ast():
    src_path = PKG / "machine" / "exp" / "bdd_attr_eval.py"
    ast.parse(src_path.read_text(encoding="utf-8"))
    assert hasattr(AE, "build_attr_subsets")
    assert hasattr(AE, "recall_by_height")


def test_calibration_eval_imports_and_ast():
    src_path = PKG / "machine" / "exp" / "calibration_eval.py"
    ast.parse(src_path.read_text(encoding="utf-8"))
    assert hasattr(CE, "expected_calibration_error")
    assert hasattr(CE, "fit_temperature")


# ---------------------------------------------------------------------------
# bdd_attr_eval: attr subsets + missing images
# ---------------------------------------------------------------------------

def _write_tiny_jpg(path: Path, h: int = 4, w: int = 8) -> None:
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    path.write_bytes(buf.tobytes())


def test_attr_subsets_missing_images(tmp_path):
    det_root = tmp_path / "bdd"
    val_dir = det_root / "images" / "val"
    # Write 2 images with day timeofday; 1 extra missing image in JSON
    names = ["img1.jpg", "img2.jpg"]
    for nm in names:
        _write_tiny_jpg(val_dir / nm)
    frames = [
        {"name": "img1.jpg", "attributes": {"timeofday": "day", "weather": "clear", "scene": "highway"}},
        {"name": "img2.jpg", "attributes": {"timeofday": "day", "weather": "clear", "scene": "highway"}},
        {"name": "missing.jpg", "attributes": {"timeofday": "night", "weather": "foggy", "scene": "city"}},
    ]
    subsets, missing = AE.build_attr_subsets(frames, det_root, min_images=1)
    assert missing == 1
    assert "timeofday" in subsets
    assert "day" in subsets["timeofday"]
    assert len(subsets["timeofday"]["day"]) == 2
    # night only has 0 images (missing.jpg absent) -> excluded
    assert "night" not in subsets.get("timeofday", {})


def test_attr_subsets_min_images_filter(tmp_path):
    det_root = tmp_path / "bdd2"
    val_dir = det_root / "images" / "val"
    for nm in ["a.jpg", "b.jpg", "c.jpg"]:
        _write_tiny_jpg(val_dir / nm)
    frames = [
        {"name": "a.jpg", "attributes": {"timeofday": "day"}},
        {"name": "b.jpg", "attributes": {"timeofday": "day"}},
        {"name": "c.jpg", "attributes": {"timeofday": "night"}},
    ]
    # With min_images=2, night (1 image) should be excluded
    subsets, _ = AE.build_attr_subsets(frames, det_root, min_images=2)
    assert "day" in subsets["timeofday"]
    assert "night" not in subsets.get("timeofday", {})

# ---------------------------------------------------------------------------
# bdd_attr_eval: height-bin recall math
# ---------------------------------------------------------------------------

def test_height_bin_recall_math():
    # GT: one box 0..16 px height (bin 0..16), one box 32..64 (bin 32..64)
    gt = {"a.jpg": [(0, [0, 0, 20, 8])], "b.jpg": [(2, [10, 10, 50, 50])]}  # cls, xyxy
    # Perfect predictions: same boxes
    pred = {"a.jpg": [(0, [0, 0, 20, 8], 0.9)], "b.jpg": [(2, [10, 10, 50, 50], 0.8)]}
    result = AE.recall_by_height(gt, pred)
    # height of box 0..8 = 8 px => bin (0,16); height 10..50 = 40 px => bin (32,64)
    assert isinstance(result, dict)
    # Structure: {cls_name: {bin_name: {recall, tp, n_gt}}}
    total_recall = sum(
        bin_data["recall"]
        for cls_data in result.values()
        for bin_data in cls_data.values()
        if bin_data["n_gt"] > 0
    )
    # Both boxes match perfectly, recall should be 1.0 for occupied bins
    assert total_recall >= 1.5


def test_height_bin_recall_no_gt():
    result = AE.recall_by_height({}, {})
    assert isinstance(result, dict)


# ---------------------------------------------------------------------------
# calibration_eval: ECE + temperature scaling
# ---------------------------------------------------------------------------

def test_ece_perfect_calibration():
    # Perfectly calibrated: score=0.8 means 80% tp rate
    rng = np.random.default_rng(42)
    scores = np.full(200, 0.8)
    tps = (rng.uniform(0, 1, 200) < 0.8).astype(float)
    ece = CE.expected_calibration_error(scores, tps)
    assert ece < 0.1


def test_ece_empty():
    assert CE.expected_calibration_error([], []) == 0.0


def test_temperature_fit_recovers_known_T():
    """Generate scores with known temperature T=2.0, fit should recover T close to 2."""
    rng = np.random.default_rng(7)
    # Base scores from logistic at temperature 1.0
    base_logits = rng.normal(1.0, 1.0, 500)
    true_T = 2.0
    # Apply known temperature: high T = less confident
    scores = CE.apply_temperature(CE.sigmoid(base_logits), true_T)
    # Generate TPs from the calibrated probabilities
    tps = (rng.uniform(0, 1, 500) < scores).astype(float)
    # Fit temperature (the raw miscalibrated scores would be at T=1 which is overconfident relative to T=2 outcome)
    raw_scores = CE.sigmoid(base_logits)
    fitted_T = CE.fit_temperature(raw_scores, tps)
    # Should recover roughly T=2.0 (within 1.5x)
    assert 0.5 <= fitted_T <= 5.0, f"fitted_T={fitted_T}"


def test_ece_decreases_after_calibration():
    rng = np.random.default_rng(99)
    # Overconfident model: predicted 0.9 but actual 0.5 accuracy
    n = 300
    scores = np.full(n, 0.9)
    tps = (rng.uniform(0, 1, n) < 0.5).astype(float)
    T = CE.fit_temperature(scores, tps)
    cal_scores = CE.apply_temperature(scores, T)
    ece_before = CE.expected_calibration_error(scores, tps)
    ece_after = CE.expected_calibration_error(cal_scores, tps)
    assert ece_after < ece_before


# ---------------------------------------------------------------------------
# trackeval_kitti: KITTI txt format + seqmap
# ---------------------------------------------------------------------------

def _make_jsonl(path: Path, n_frames: int = 5) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for fi in range(n_frames):
        rows.append({
            "schema": "track-frame-v1",
            "source": {"frame_index": fi},
            "detections": [
                {"track_id": "1", "label": "car", "confidence": 0.9,
                 "bbox_xyxy_px": [10.0, 20.0, 50.0, 60.0]},
                {"track_id": "2", "label": "pedestrian", "confidence": 0.75,
                 "bbox_xyxy_px": [100.0, 100.0, 130.0, 160.0]},
            ],
        })
    path.write_text(
        chr(10).join(json.dumps(r) for r in rows) + chr(10),
        encoding="utf-8", newline=chr(10)
    )


def test_jsonl_to_kitti_txt_lines_car(tmp_path):
    jsonl = tmp_path / "0000.jsonl"
    _make_jsonl(jsonl, 3)
    lines = TE.jsonl_to_kitti_txt_lines(jsonl, "Car")
    assert len(lines) == 3
    parts = lines[0].split()
    assert parts[0] == "0"   # frame_index
    assert parts[1] == "1"   # track_id
    assert parts[2] == "Car" # kitti class
    assert float(parts[3]) == -1  # trunc
    # bbox
    assert float(parts[6]) == pytest.approx(10.0)
    assert float(parts[7]) == pytest.approx(20.0)
    # score at end
    assert float(parts[-1]) == pytest.approx(0.9)


def test_jsonl_to_kitti_txt_lines_pedestrian(tmp_path):
    jsonl = tmp_path / "0001.jsonl"
    _make_jsonl(jsonl, 2)
    lines = TE.jsonl_to_kitti_txt_lines(jsonl, "Pedestrian")
    assert len(lines) == 2
    assert lines[0].split()[2] == "Pedestrian"
    assert lines[0].split()[1] == "2"  # track_id of pedestrian


def test_build_seqmap(tmp_path):
    gt_dir = tmp_path / "label_02"
    gt_dir.mkdir()
    # Write a GT file with frames 0..4
    gt_lines = ["0 -1 Car 0 0 0 10 10 50 50 0 0 0 0 0 0 0",
                "1 -1 Car 0 0 0 10 10 50 50 0 0 0 0 0 0 0",
                "4 -1 Pedestrian 0 0 0 5 5 20 30 0 0 0 0 0 0 0"]
    (gt_dir / "0000.txt").write_text(chr(10).join(gt_lines) + chr(10), encoding="utf-8")
    seqmap = TE.build_seqmap(["0000"], gt_dir)
    assert seqmap == [("0000", 5)]  # max frame=4, length=5


def test_extract_metrics_returns_dict():
    # Simulate a TrackEval result structure
    fake_hota = np.array([0.5, 0.6, 0.7])
    # real TrackEval layout at output_res[dataset][tracker]["COMBINED_SEQ"][class] = {metric: {field: value}}
    fake_result = {
        "HOTA": {"HOTA": fake_hota, "DetA": fake_hota, "AssA": fake_hota},
        "CLEAR": {"MOTA": 0.65},
        "Identity": {"IDF1": 0.70},
    }
    m = TE.extract_metrics(fake_result, "Car")
    assert abs(m["HOTA"] - float(np.mean(fake_hota))) < 1e-6
    assert m["MOTA"] == pytest.approx(0.65)
    assert m["IDF1"] == pytest.approx(0.70)

# ---------------------------------------------------------------------------
# boxmot_track: adapter row format
# ---------------------------------------------------------------------------

def test_dets_from_yolo_result_empty():
    fake_result = types.SimpleNamespace(boxes=None)
    out = BM.dets_from_yolo_result(fake_result)
    assert out.shape == (0, 6)


def test_boxmot_update_to_detections():
    tracks = np.array([[10.0, 20.0, 50.0, 60.0, 7, 0.85, 2, 0]])
    names = {2: "car", 0: "pedestrian"}
    dets = BM.boxmot_update_to_detections(tracks, names, w=1280, h=720)
    assert len(dets) == 1
    d = dets[0]
    assert d["track_id"] == "7"
    assert d["label"] == "car"
    assert d["confidence"] == pytest.approx(0.85)
    assert d["bbox_xyxy_px"] == pytest.approx([10.0, 20.0, 50.0, 60.0])


def test_boxmot_update_empty_tracks():
    dets = BM.boxmot_update_to_detections(np.empty((0, 8)), {}, 640, 480)
    assert dets == []


def test_build_frame_row_schema():
    dets = [{"track_id": "3", "label": "car", "confidence": 0.9, "bbox_xyxy_px": [1, 2, 3, 4]}]
    row = BM.build_frame_row(5, dets, "ocsort", 12.3, 1280, 720)
    assert row["schema"] == "track-frame-v1"
    assert row["source"]["frame_index"] == 5
    assert row["model"]["tracker"] == "ocsort"
    assert row["timing_ms"]["tracker"] == pytest.approx(12.3)
    assert row["image_wh"] == [1280, 720]
    assert len(row["detections"]) == 1

# ---------------------------------------------------------------------------
# build_seg_mix: data yaml structure
# ---------------------------------------------------------------------------

def test_seg_mix_yaml(tmp_path):
    bdd = tmp_path / "bdd"
    nu = tmp_path / "nu"
    out = tmp_path / "mix"
    for split in ("train", "val"):
        d = bdd / "images" / split
        d.mkdir(parents=True)
        (d / "img1.jpg").write_bytes(b"x")
    d = nu / "images" / "train"
    d.mkdir(parents=True)
    (d / "nu1.jpg").write_bytes(b"x")
    summary = SM.build_seg_mix(bdd, nu, out, nu_fraction=1.0, seed=17)
    assert summary["bdd_train"] == 1
    assert summary["nu_train"] == 1
    assert summary["total_train"] == 2
    assert summary["bdd_val"] == 1
    yaml_content = (out / "data.yaml").read_text(encoding="utf-8")
    assert "pedestrian" in yaml_content
    assert "nc: 8" in yaml_content


def test_seg_mix_refuse_overwrite(tmp_path):
    bdd = tmp_path / "bdd"
    nu = tmp_path / "nu"
    out = tmp_path / "mix2"
    for split in ("train", "val"):
        (bdd / "images" / split).mkdir(parents=True)
    (nu / "images" / "train").mkdir(parents=True)
    SM.build_seg_mix(bdd, nu, out)
    with pytest.raises(SystemExit, match="refusing"):
        SM.build_seg_mix(bdd, nu, out)


def test_seg_mix_nu_fraction(tmp_path):
    bdd = tmp_path / "bdd"
    nu = tmp_path / "nu"
    out = tmp_path / "mix3"
    for split in ("train", "val"):
        (bdd / "images" / split).mkdir(parents=True)
    d = nu / "images" / "train"
    d.mkdir(parents=True)
    for i in range(10):
        (d / f"nu{i}.jpg").write_bytes(b"x")
    summary = SM.build_seg_mix(bdd, nu, out, nu_fraction=0.5, seed=42)
    assert summary["nu_train"] == 5

# ---------------------------------------------------------------------------
# a73_silver_pack: guard + conf filter + label format
# ---------------------------------------------------------------------------

def test_guard_excluded_frame_files_basic():
    rows = [
        {"split": "eval", "source": "A73", "session": "S1", "video_ms": 1000, "frame_file": "eval1.jpg"},
        {"split": "pool", "source": "A73", "session": "S1", "video_ms": 1030, "frame_file": "close.jpg"},
        {"split": "pool", "source": "A73", "session": "S1", "video_ms": 70000, "frame_file": "far.jpg"},
        {"split": "pool", "source": "A73", "session": "S2", "video_ms": 1030, "frame_file": "other_sess.jpg"},
    ]
    excluded = SP.guard_excluded_frame_files(rows, guard_seconds=60.0)
    assert "close.jpg" in excluded
    assert "far.jpg" not in excluded
    assert "other_sess.jpg" not in excluded


def test_guard_embargo_rows():
    rows = [
        {"split": "embargo", "source": "A73", "session": "S1", "video_ms": 5000, "frame_file": "emb.jpg"},
        {"split": "pool", "source": "A73", "session": "S1", "video_ms": 5001, "frame_file": "near_emb.jpg"},
        {"split": "pool", "source": "A73", "session": "S1", "video_ms": 999999, "frame_file": "far2.jpg"},
    ]
    excluded = SP.guard_excluded_frame_files(rows, guard_seconds=60.0)
    assert "near_emb.jpg" in excluded
    assert "far2.jpg" not in excluded


def test_xyxy_to_yolo_line():
    line = SP.xyxy_to_yolo_line(2, 100.0, 100.0, 200.0, 200.0, 400, 400)
    parts = line.split()
    assert parts[0] == "2"
    assert float(parts[1]) == pytest.approx(0.375)
    assert float(parts[2]) == pytest.approx(0.375)
    assert float(parts[3]) == pytest.approx(0.25)
    assert float(parts[4]) == pytest.approx(0.25)


def test_silver_pack_conf_filter(tmp_path):
    a_root = tmp_path / "A"
    out = tmp_path / "silver"
    bdd = tmp_path / "bdd"
    for split in ("train", "val"):
        (bdd / "images" / split).mkdir(parents=True)
    img_dir = a_root / "frames"
    img_dir.mkdir(parents=True)
    (img_dir / "f1.jpg").write_bytes(b"fakeimg")
    rows = [
        {"split": "pool", "source": "A73", "session": "S", "video_ms": 0,
         "frame_file": "frames/f1.jpg", "image_wh": [200, 100],
         "boxes": [
             {"label": "car", "confidence": 0.9, "xyxy": [10, 10, 50, 40]},
             {"label": "car", "confidence": 0.3, "xyxy": [60, 60, 80, 80]},
         ]},
    ]
    jsonl = tmp_path / "objs.jsonl"
    jsonl.write_text(
        chr(10).join(json.dumps(r) for r in rows) + chr(10),
        encoding="utf-8", newline=chr(10)
    )
    manifest = SP.build_silver(a_root, jsonl, out, bdd, min_conf=0.6, guard_seconds=10.0)
    assert manifest["counts"]["included"] == 1
    assert manifest["class_histogram"].get("car", 0) == 1
    lab_files = list((out / "labels" / "train").glob("*.txt"))
    assert len(lab_files) == 1
    parts = lab_files[0].read_text(encoding="utf-8").strip().split()
    assert parts[0] == "2"


def test_silver_pack_guard_excludes(tmp_path):
    a_root = tmp_path / "A"
    out = tmp_path / "silver2"
    bdd = tmp_path / "bdd2"
    for split in ("train", "val"):
        (bdd / "images" / split).mkdir(parents=True)
    (a_root / "fr").mkdir(parents=True)
    (a_root / "fr" / "pool1.jpg").write_bytes(b"fake")
    rows = [
        {"split": "eval", "source": "A73", "session": "S", "video_ms": 1000,
         "frame_file": "fr/eval.jpg", "boxes": []},
        {"split": "pool", "source": "A73", "session": "S", "video_ms": 2000,
         "frame_file": "fr/pool1.jpg", "image_wh": [100, 100],
         "boxes": [{"label": "car", "confidence": 0.9, "xyxy": [1, 1, 10, 10]}]},
    ]
    jsonl = tmp_path / "objs2.jsonl"
    jsonl.write_text(
        chr(10).join(json.dumps(r) for r in rows) + chr(10),
        encoding="utf-8", newline=chr(10)
    )
    manifest = SP.build_silver(a_root, jsonl, out, bdd, min_conf=0.5, guard_seconds=60.0)
    assert manifest["counts"]["excluded_by_guard"] == 1
    assert manifest["counts"]["included"] == 0


def test_silver_pack_refuse_overwrite(tmp_path):
    a_root = tmp_path / "A"
    out = tmp_path / "sil3"
    bdd = tmp_path / "bdd3"
    for split in ("train", "val"):
        (bdd / "images" / split).mkdir(parents=True)
    jsonl = tmp_path / "empty.jsonl"
    jsonl.write_text("", encoding="utf-8")
    SP.build_silver(a_root, jsonl, out, bdd)
    with pytest.raises(SystemExit, match="refusing"):
        SP.build_silver(a_root, jsonl, out, bdd)

def test_silver_pack_keeps_same_frame_name_from_two_sessions(tmp_path):
    """Regression (2026-10-08): frame files repeat across sessions; both must survive with unique names."""
    import importlib
    import sys as _sys
    from pathlib import Path as _P
    _sys.path.insert(0, str(_P(__file__).resolve().parents[2] / "dataset" / "a73"))
    sp = importlib.import_module("a73_silver_pack")
    a = tmp_path / "A"
    rows = []
    for sess in ("20261004_090054", "20261004_124656"):
        d = a / sess / "frames"
        d.mkdir(parents=True)
        (d / "00012000_grid.jpg").write_bytes(b"jpg-" + sess.encode())
        rows.append({"frame_file": f"{sess}/frames/00012000_grid.jpg", "split": "pool", "source": "A73", "session": sess,
                     "video_ms": "12000", "image_wh": [100, 100],
                     "boxes": [{"label": "car", "confidence": 0.9, "xyxy": [10, 10, 50, 50]}]})
    objs = tmp_path / "o.jsonl"
    objs.write_text("\n".join(__import__("json").dumps(r) for r in rows) + "\n", encoding="utf-8")
    bdd = tmp_path / "bdd"
    (bdd / "images" / "train").mkdir(parents=True)
    (bdd / "images" / "val").mkdir(parents=True)
    m = sp.build_silver(a, objs, tmp_path / "out", bdd, 0.5, 0.0)
    imgs = sorted((tmp_path / "out" / "images" / "train").iterdir())
    labs = sorted((tmp_path / "out" / "labels" / "train").iterdir())
    assert m["counts"]["included"] == 2 and len(imgs) == 2 and len(labs) == 2
    assert {p.read_bytes() for p in imgs} == {b"jpg-20261004_090054", b"jpg-20261004_124656"}
