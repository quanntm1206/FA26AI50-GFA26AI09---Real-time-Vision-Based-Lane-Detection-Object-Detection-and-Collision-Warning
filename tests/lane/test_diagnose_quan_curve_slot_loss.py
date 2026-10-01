import pytest

from scripts.diagnose_quan_curve_slot_loss import diagnose


def test_causal_memory_is_bounded_and_never_uses_future_slot():
    features, predictions = [], []
    for frame in range(8):
        sample = f"ep__f{frame:03d}"
        features.append({"sample_id": sample, "episode_id": "ep", "scenario": "curve",
                         "side": "right", "frame_index": frame, "timestamp_ns": frame * 100_000_000,
                         "slots": {"0": None, "1": None,
                                   "2": {"x_norm": 0.7} if frame in (0, 7) else None, "3": None}})
        predictions.append({"sample_id": sample, "truth_state": "crossed",
                            "prediction": "unknown"})
    report = diagnose(features, predictions, max_age_frames=5)
    group = report["groups"]["curve:right:crossed"]
    assert group["direct_slot"] == 2
    assert group["missing_with_recent_causal_slot"] == 5
    assert group["missing_without_recent_slot"] == 1
    assert report["rows"][6]["last_seen_age_frames"] == 6
    with pytest.raises(ValueError, match="locked"):
        diagnose(features, predictions, max_age_frames=6)
