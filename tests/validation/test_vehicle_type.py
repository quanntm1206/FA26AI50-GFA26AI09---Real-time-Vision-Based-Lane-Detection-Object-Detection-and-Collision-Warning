"""Synthetic tests for crop_v1 / decide / TrackVoter / height prior (no real images)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from adas_baselines.app.range_size_prior import RangeSizePrior
from adas_baselines.app.vehicle_type import (
    EDGE_PX,
    TrackVoter,
    bilinear_resize,
    crop_v1,
    decide,
    height_prior_with_type,
    maybe_softmax,
    preprocess_crop_v1,
    touches_edge,
)


def test_bilinear_resize_hand_computed_2x2_to_1x1():
    # single pixel = average of 4 with half-pixel centres at (0.5,0.5) in 1x1 -> src (0.5,0.5)
    img = np.array([[10, 20], [30, 40]], dtype=np.float64)
    out = bilinear_resize(img, 1, 1)
    assert out.shape == (1, 1)
    # src=(0+0.5)/1 - 0.5 = 0.5 -> bilinear of 4 corners equal weight
    assert out[0, 0] == pytest.approx(25.0)


def test_bilinear_resize_hand_computed_2x2_to_2x2_identityish():
    img = np.array([[1.0, 2.0], [3.0, 4.0]])
    out = bilinear_resize(img, 2, 2)
    # half-pixel mapping at integer grid points lands on pixels
    assert out[0, 0] == pytest.approx(1.0)
    assert out[0, 1] == pytest.approx(2.0)
    assert out[1, 0] == pytest.approx(3.0)
    assert out[1, 1] == pytest.approx(4.0)


def test_crop_v1_geometry_and_size():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(200, 300, 3), dtype=np.uint8)
    box = [50.0, 40.0, 150.0, 160.0]
    crop = crop_v1(img, box)
    assert crop is not None
    assert crop.shape == (224, 224, 3)
    # empty / tiny reject
    assert crop_v1(img, [10.0, 10.0, 12.0, 12.0]) is None
    # margin truncation at border
    edge = crop_v1(img, [0.0, 0.0, 80.0, 80.0])
    assert edge is not None and edge.shape == (224, 224, 3)


def test_preprocess_crop_v1_nchw():
    crop = np.full((224, 224, 3), 255, dtype=np.uint8)
    t = preprocess_crop_v1(crop)
    assert t.shape == (1, 3, 224, 224)
    assert float(t.max()) == pytest.approx(1.0)


def test_maybe_softmax_detects_probs():
    probs = np.array([0.1, 0.2, 0.7], dtype=np.float32)
    out = maybe_softmax(probs)
    assert out == pytest.approx(probs)
    logits = np.array([0.0, 0.0, 0.0])
    s = maybe_softmax(logits)
    assert s.sum() == pytest.approx(1.0)
    assert abs(s[0] - 1.0 / 3.0) < 1e-6


def test_decide_table():
    thr = {
        "min_box_height_px": 48,
        "min_confidence": {"car": 0.7, "truck": 0.6},
        "output_label_map": {"truck": {"single_unit_truck": "heavy_truck", "articulated_truck": "heavy_truck"}},
    }
    assert decide("car", 47, "low", 0.99, thr) is None
    assert decide("car", 50, "low", 0.69, thr) is None
    d = decide("car", 50, "low", 0.71, thr)
    assert d == {"label": "low", "confidence": 0.71, "model_id": "vehicle_type"}
    d2 = decide("truck", 50, "single_unit_truck", 0.61, thr, model_id="vt_truck")
    assert d2["label"] == "heavy_truck"
    assert decide("bus", 100, "low", 0.9, thr) is None
    with pytest.raises(ValueError):
        decide("car", 50, "not_a_class", 0.9, thr)


def test_track_voter_agree_stop_reset_forget():
    calls = []

    def classify(img, label, box):
        calls.append((label, tuple(box)))
        # alternating conf but same label until reset
        return {"label": "low", "confidence": 0.8, "model_id": "m"}

    voter = TrackVoter(classify, classify_every=5, stable_after=3, forget_after=60)
    img = np.zeros((10, 10, 3), np.uint8)
    box = [0, 0, 10, 10]
    # first appearance -> classify (last_classify_at=1)
    out = voter.classify_frame(img, [("car", box, "t1")])
    assert out[0]["label"] == "low"
    assert len(calls) == 1
    # appearances 2..5: gap < classify_every
    for _ in range(4):
        voter.classify_frame(img, [("car", box, "t1")])
    assert len(calls) == 1
    # appearance 6: 6-1 >= 5 -> classify again
    voter.classify_frame(img, [("car", box, "t1")])
    assert len(calls) == 2
    # appearance 11: third classify -> stable (3 agreeing)
    for _ in range(4):
        voter.classify_frame(img, [("car", box, "t1")])
    assert len(calls) == 2
    voter.classify_frame(img, [("car", box, "t1")])  # app 11
    assert len(calls) == 3
    # further appearances: stable, no more classify
    for _ in range(10):
        voter.classify_frame(img, [("car", box, "t1")])
    assert len(calls) == 3
    # detector class change resets
    def classify_truck(img, label, box):
        calls.append((label, tuple(box)))
        return {"label": "heavy_truck", "confidence": 0.9, "model_id": "m"}

    voter._classify = classify_truck
    out = voter.classify_frame(img, [("truck", box, "t1")])
    assert len(calls) == 4
    assert out[0]["label"] == "heavy_truck"
    # forget after 60 unseen frames
    for _ in range(61):
        voter.classify_frame(img, [("car", box, "other")])
    assert "t1" not in voter._tracks


def test_height_prior_mixture_hand_computed():
    prior = {
        "classes": {"car": {"height_m": 1.5, "sigma_m": 0.2}},
        "vehicle_types": {"low": {"height_m": 1.4, "sigma_m": 0.1}},
    }
    box = [20.0, 20.0, 100.0, 100.0]  # h=80 >= 48, not near edge
    image_wh = (400, 300)
    w = 0.6
    mu_exp = w * 1.4 + (1 - w) * 1.5
    second = w * (0.1**2 + 1.4**2) + (1 - w) * (0.2**2 + 1.5**2)
    sd_exp = math.sqrt(second - mu_exp * mu_exp)
    mu, sd, key = height_prior_with_type(prior, "car", box, image_wh, ("low", w))
    assert key == "vehicle_types.low"
    assert mu == pytest.approx(mu_exp)
    assert sd == pytest.approx(sd_exp)
    # edge box falls back to class prior
    edge_box = [0.0, 20.0, 50.0, 100.0]
    assert touches_edge(edge_box, image_wh, edge_px=EDGE_PX)
    mu2, sd2, key2 = height_prior_with_type(prior, "car", edge_box, image_wh, ("low", w))
    assert key2 == "classes.car"
    assert mu2 == pytest.approx(1.5)


def test_estimate_with_type_matches_mixture():
    root = {
        "classes": {"car": {"height_m": 1.5, "sigma_m": 0.2}},
        "vehicle_types": {"low": {"height_m": 1.4, "sigma_m": 0.1}},
    }
    prior = RangeSizePrior.from_dict(root)
    fy = 700.0
    box_h = 80.0
    box = [20.0, 20.0, 100.0, 100.0]
    est = prior.estimate_with_type(
        "car", box_h, fy, ("low", 0.5), bumper_offset_m=0.0, box_xyxy=box, image_wh=(400, 300)
    )
    assert est is not None
    mu, sd, _ = height_prior_with_type(root, "car", box, (400, 300), ("low", 0.5))
    range_cam = fy * mu / box_h
    assert est.range_m == pytest.approx(range_cam)
    assert est.sigma_m == pytest.approx(range_cam * math.sqrt((sd / mu) ** 2 + (2.0 / box_h) ** 2))
