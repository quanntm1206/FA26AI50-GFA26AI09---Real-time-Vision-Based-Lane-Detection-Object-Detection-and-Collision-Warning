from scripts.refine_quan_wheel_semantic_causal import refine


def _row(index, label, delta=None, reason="STRIPE_FIT_UNSUPPORTED"):
    wheels = []
    for name in ("front", "rear"):
        wheel = {"wheel": name, "label": label, "reason": reason}
        if delta is not None:
            wheel.update(signed_image_delta_px=delta, uncertainty_px=12)
        wheels.append(wheel)
    return {"sample_id": f"e__f{index:03d}", "episode_id": "e", "frame_index": index,
            "wheels": wheels, "label": label, "reason_codes": [reason] if label == "unknown" else []}


def test_fills_only_when_prior_margin_beats_drift_bound():
    rows = refine([_row(0, "not_crossed", 150), _row(1, "unknown"), _row(2, "unknown"),
                   _row(3, "unknown"), _row(4, "unknown")])
    assert [row["label"] for row in rows] == ["not_crossed"] * 4 + ["unknown"]


def test_does_not_override_near_boundary_or_gap():
    rows = refine([_row(0, "crossed", -200), _row(1, "unknown", reason="NEAR_CROSSING_BOUNDARY"),
                   _row(3, "unknown")])
    assert [row["label"] for row in rows] == ["crossed", "unknown", "unknown"]
