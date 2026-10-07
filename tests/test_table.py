from geodepth.data.table import join_type_probs


def test_join_type_probs_missing_rows_get_none():
    objs = [{"object_id": "a", "kitti_class": "Car"}, {"object_id": "b", "kitti_class": "Pedestrian"}]
    probs = [{"object_id": "a", "head": "car", "probs": {"low": 1.0}}]
    out = join_type_probs(objs, probs)
    assert out[0]["head"] == "car" and out[0]["type_probs"] == {"low": 1.0}
    assert out[1]["head"] is None and out[1]["type_probs"] is None
