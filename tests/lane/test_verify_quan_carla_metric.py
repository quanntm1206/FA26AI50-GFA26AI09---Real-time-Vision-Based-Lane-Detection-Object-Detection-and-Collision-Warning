import pytest

from scripts.verify_quan_carla_metric import close


def test_metric_replay_comparison_rejects_changed_value_or_shape() -> None:
    close({"a": [1, 2], "b": 0.1}, {"a": [1, 2], "b": 0.1})
    with pytest.raises(AssertionError):
        close({"a": 0.1}, {"a": 0.2})
    with pytest.raises(AssertionError):
        close({"a": 1}, {"b": 1})
