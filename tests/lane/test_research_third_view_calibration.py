from scripts.research_third_view_calibration import selected_ids
from scripts.research_third_view_upper_bound import vector


def test_selected_third_view_samples_are_unique_and_seed_split():
    ids = selected_ids()
    assert len(ids) == len(set(ids)) == 48
    assert sum("__s201__" in sample_id for sample_id in ids) == 24
    assert sum("__s211__" in sample_id for sample_id in ids) == 24


def test_onboard_feature_vector_does_not_use_oracle_label_or_pose():
    row = {"side": "left", "slots": {str(i): None for i in range(4)},
           "gt_m": 999.0, "pose_world": {"location": [123, 456, 789]}}
    baseline = vector(row)
    row["gt_m"] = -999.0
    row["pose_world"] = {"location": [0, 0, 0]}
    changed = vector(row)
    assert baseline[0] == changed[0] == 1.0
    assert len(baseline) == len(changed) == 17
    assert all((a == b) or (a != a and b != b) for a, b in zip(baseline, changed))
