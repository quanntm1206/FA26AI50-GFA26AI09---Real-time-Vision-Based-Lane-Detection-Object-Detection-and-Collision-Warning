"""P2: official_filter evaluator, conf=None track kwargs, botsort freeze (synthetic only)."""
from __future__ import annotations

import hashlib
import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
PKG = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PKG / "machine"), str(PKG / "gates")]
import track_tools as T  # noqa: E402

BOX_A = [100, 100, 200, 200]  # height 100
BOX_SMALL = [10, 10, 30, 30]  # height 20
BOX_B = [400, 100, 500, 200]


def test_official_filter_excludes_truncated_occluded_small_and_small_preds():
    gt = {
        0: [
            (1, "Car", BOX_A, 0.0, 0),
            (2, "Car", BOX_B, 1.0, 0),
            (3, "Car", [600, 100, 700, 200], 0.0, 3),
            (4, "Car", [50, 50, 70, 70], 0.0, 0),
        ]
    }
    pred = {
        0: [
            ("10", "car", BOX_A),
            ("11", "car", BOX_B),
            ("12", "car", [600, 100, 700, 200]),
            ("13", "car", [800, 100, 900, 200]),
            ("14", "car", BOX_SMALL),
        ]
    }
    raw = T.summarize([T.evaluate_sequence(gt, pred, "Car", official_filter=False)])
    assert raw["GT"] == 4 and raw["FN"] == 1 and raw["FP"] == 2

    filt = T.summarize([T.evaluate_sequence(gt, pred, "Car", official_filter=True)])
    assert filt["GT"] == 1 and filt["FN"] == 0 and filt["FP"] == 1
    assert filt["MOTA"] == pytest.approx(1 - 1 / 1)


def test_without_official_filter_matches_hand_counts():
    gt = {0: [(1, "Car", BOX_A), (2, "Car", BOX_B)]}
    pred = {0: [("7", "car", BOX_A)]}
    s = T.summarize([T.evaluate_sequence(gt, pred, "Car")])
    assert s["GT"] == 2 and s["FN"] == 1 and s["FP"] == 0 and s["IDF1"] == pytest.approx(2 * 1 / (2 + 1))

class _EmptyBoxes:
    xyxy = conf = cls = id = None
    def __len__(self):
        return 0

class _Capture:
    def __init__(self):
        self.kwargs = None
        self.predictor = None

    def track(self, img, **kwargs):
        self.kwargs = kwargs
        res = types.SimpleNamespace(
            boxes=_EmptyBoxes(), masks=None, names={},
            speed={"preprocess": 0, "inference": 0, "postprocess": 0},
        )
        return [res]


def test_conf_none_omits_conf_kwarg(tmp_path):
    model = _Capture()
    yaml = tmp_path / "bytetrack.yaml"
    yaml.write_text("tracker_type: bytetrack" + chr(10), encoding="utf-8")
    import numpy as np
    img = np.zeros((32, 48, 3), dtype=np.uint8)
    meta = {"model_id": "yolov8s", "task": "detect", "weights_sha256": "ab" * 32}
    T.object_frame_record(model, yaml, img, "s_000000", 0, "s", 0, meta, None, None, "0")
    assert "conf" not in model.kwargs
    T.object_frame_record(model, yaml, img, "s_000001", 0, "s", 1, meta, None, 0.25, "0")
    assert model.kwargs.get("conf") == 0.25


def test_botsort_frozen_yaml_copied_and_sha(tmp_path, monkeypatch):
    pkg = tmp_path / "ultralytics"
    cfg = pkg / "cfg" / "trackers"
    cfg.mkdir(parents=True)
    body = "tracker_type: botsort" + chr(10) + "track_high_thresh: 0.5" + chr(10)
    (cfg / "botsort.yaml").write_bytes(body.encode("utf-8"))
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    fake = types.ModuleType("ultralytics")
    fake.__file__ = str(pkg / "__init__.py")
    monkeypatch.setitem(sys.modules, "ultralytics", fake)
    dst_dir = tmp_path / "out"
    dst = T.frozen_tracker_yaml(dst_dir, "botsort")
    assert dst.name == "botsort.yaml" and dst.is_file()
    assert dst.read_text(encoding="utf-8") == body
    assert len(T.sha256(dst)) == 64 and T.sha256(dst) == hashlib.sha256(body.encode("utf-8")).hexdigest()
