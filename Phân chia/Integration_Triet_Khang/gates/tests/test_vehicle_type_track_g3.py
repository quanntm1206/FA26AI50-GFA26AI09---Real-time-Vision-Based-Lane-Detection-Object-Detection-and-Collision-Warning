"""Task G3: FP16 half kwarg + VehicleTypeTrackVoter (synthetic fake models only)."""
from __future__ import annotations

import json
import shutil
import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("numpy")
import numpy as np

PKG = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PKG / "machine"), str(PKG / "gates")]
import track_tools as T  # noqa: E402
import vehicle_type_infer as VI  # noqa: E402


class _EmptyBoxes:
    xyxy = conf = cls = id = None

    def __len__(self):
        return 0


class _CaptureTrack:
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


def test_half_passed_to_model_track(tmp_path):
    model = _CaptureTrack()
    yaml = tmp_path / "botsort.yaml"
    yaml.write_text("tracker_type: botsort" + chr(10), encoding="utf-8")
    img = np.zeros((32, 48, 3), dtype=np.uint8)
    meta = {"model_id": "yolov8s", "task": "detect", "weights_sha256": "ab" * 32}
    T.object_frame_record(model, yaml, img, "s_000000", 0, "s", 0, meta, None, 0.25, "0")
    assert model.kwargs.get("half") is True
    assert T.DEFAULT_HALF is True
    T.object_frame_record(model, yaml, img, "s_000001", 0, "s", 1, meta, None, 0.25, "0", half=False)
    assert model.kwargs.get("half") is False


class _FakePredictModel:
    def __init__(self, top1=0, conf=0.9, name="tall"):
        self.kwargs = None
        self.names = {top1: name}
        self._top1 = top1
        self._conf = conf

    def predict(self, crops, **kwargs):
        self.kwargs = kwargs
        out = []
        for _ in crops:
            probs = types.SimpleNamespace(top1=self._top1, top1conf=self._conf)
            out.append(types.SimpleNamespace(probs=probs))
        return out


def _clf_with_fake(half=True, conf=0.9, name="tall"):
    clf = object.__new__(VI.VehicleTypeClassifier)
    clf.thr = {"min_box_height_px": 48, "min_confidence": {"car": 0.7, "truck": 0.6},
               "output_label_map": {"truck": {"articulated_truck": "heavy_truck", "single_unit_truck": "heavy_truck"}}}
    clf.device = "cpu"
    clf.half = half
    fake = _FakePredictModel(conf=conf, name=name)
    clf.models = {"car": (fake, "yolo11s-cls-car"), "truck": (fake, "yolo11s-cls-truck")}
    return clf, fake


def test_half_passed_to_classifier_predict(monkeypatch):
    clf, fake = _clf_with_fake(half=True)
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    monkeypatch.setattr(VI, "crop", lambda img, box: np.zeros((64, 64, 3), dtype=np.uint8))
    out = clf.classify_frame(img, [("car", [10, 10, 100, 120])])
    assert fake.kwargs is not None and fake.kwargs.get("half") is True
    assert out[0]["label"] == "tall"
    clf2, fake2 = _clf_with_fake(half=False)
    clf2.classify_frame(img, [("car", [10, 10, 100, 120])])
    assert fake2.kwargs.get("half") is False


class _ScriptedClf:
    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = []
        self.half = True

    def classify_frame(self, img, dets):
        self.calls.append(list(dets))
        if not self.answers:
            return [None] * len(dets)
        batch = self.answers.pop(0)
        assert len(batch) == len(dets)
        return batch


def test_voter_cadence_and_stable_stop():
    answers = [
        [{"label": "tall", "confidence": 0.8, "model_id": "m"}],
        [{"label": "tall", "confidence": 0.9, "model_id": "m"}],
        [{"label": "low", "confidence": 0.95, "model_id": "m"}],
    ]
    clf = _ScriptedClf(answers)
    voter = VI.VehicleTypeTrackVoter(clf, classify_every=2, stable_after=2, forget_after=60)
    img = np.zeros((8, 8, 3), dtype=np.uint8)
    box = [0, 0, 50, 80]
    r1 = voter.classify_frame(img, [("car", box, "7")])
    assert r1[0]["label"] == "tall" and len(clf.calls) == 1
    r2 = voter.classify_frame(img, [("car", box, "7")])
    assert r2[0]["label"] == "tall" and len(clf.calls) == 1
    r3 = voter.classify_frame(img, [("car", box, "7")])
    assert r3[0]["label"] == "tall" and len(clf.calls) == 2
    assert r3[0]["confidence"] == round((0.8 + 0.9) / 2, 4)
    voter.classify_frame(img, [("car", box, "7")])
    voter.classify_frame(img, [("car", box, "7")])
    assert len(clf.calls) == 2


def test_voter_null_until_first_decision_and_aggregation():
    clf = _ScriptedClf([
        [None],
        [{"label": "low", "confidence": 0.7, "model_id": "m"}],
        [{"label": "tall", "confidence": 0.8, "model_id": "m"}],
        [{"label": "low", "confidence": 0.9, "model_id": "m"}],
    ])
    voter = VI.VehicleTypeTrackVoter(clf, classify_every=1, stable_after=99, forget_after=60)
    img = np.zeros((4, 4, 3), dtype=np.uint8)
    box = [0, 0, 40, 60]
    assert voter.classify_frame(img, [("car", box, "1")])[0] is None
    r = voter.classify_frame(img, [("car", box, "1")])[0]
    assert r == {"label": "low", "confidence": 0.7, "model_id": "m"}
    voter.classify_frame(img, [("car", box, "1")])
    r = voter.classify_frame(img, [("car", box, "1")])[0]
    assert r["label"] == "low" and r["confidence"] == round((0.7 + 0.9) / 2, 4)


def test_voter_label_change_resets_and_forgetting():
    clf = _ScriptedClf([
        [{"label": "tall", "confidence": 0.9, "model_id": "m"}],
        [{"label": "work_van", "confidence": 0.85, "model_id": "t"}],
    ])
    voter = VI.VehicleTypeTrackVoter(clf, classify_every=5, stable_after=3, forget_after=2)
    img = np.zeros((4, 4, 3), dtype=np.uint8)
    box = [0, 0, 40, 60]
    assert voter.classify_frame(img, [("car", box, "9")])[0]["label"] == "tall"
    assert voter.classify_frame(img, [("truck", box, "9")])[0]["label"] == "work_van"
    assert len(voter._tracks["9"]["decisions"]) == 1
    clf.answers = [[{"label": "low", "confidence": 0.8, "model_id": "m"}]]
    voter.classify_frame(img, [])
    voter.classify_frame(img, [])
    voter.classify_frame(img, [])
    assert "9" not in voter._tracks
    r = voter.classify_frame(img, [("car", box, "9")])[0]
    assert r["label"] == "low" and len(voter._tracks["9"]["decisions"]) == 1


def test_voter_no_track_id_matches_per_frame():
    clf_f = _ScriptedClf([[{"label": "tall", "confidence": 0.88, "model_id": "m"}]])
    base = clf_f.classify_frame(np.zeros((4, 4, 3), dtype=np.uint8), [("car", [0, 0, 40, 60])])
    clf = _ScriptedClf([[{"label": "tall", "confidence": 0.88, "model_id": "m"}]])
    voter = VI.VehicleTypeTrackVoter(clf, classify_every=5, stable_after=3)
    out = voter.classify_frame(np.zeros((4, 4, 3), dtype=np.uint8), [("car", [0, 0, 40, 60], None)])
    assert out == base


def test_trk01_half_mismatch_fails(tmp_path):
    from checks import trk_01, FAIL
    fx = PKG / "gates" / "fixtures" / "trk_v2_pass"
    sub = tmp_path / "sub"
    shutil.copytree(fx, sub)
    man = json.loads((sub / "tracking" / "tracking_metrics.json").read_text(encoding="utf-8"))
    man["half"] = False
    (sub / "tracking" / "tracking_metrics.json").write_text(json.dumps(man, indent=1) + chr(10), encoding="utf-8")
    r = trk_01(sub, "machine_3_heavy")
    assert r.status == FAIL
    assert any("half" in d for d in r.details)

