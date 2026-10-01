"""R2 compares pruning against the same frozen Q2 assessments by index."""

import pytest

from scripts.compare_quan_pruned_proposals import compare_selection


def _a(side):
    return {"matched_side": side}


def test_pruning_removes_unknown_without_losing_matched_sides() -> None:
    result = compare_selection([_a("left"), _a("right"), _a("unknown")], [0, 1])
    assert result["original_sides"] == ["left", "right"]
    assert result["selected_sides"] == ["left", "right"]
    assert result["removed_unknown_count"] == 1
    assert result["lost_sides"] == []


def test_wrong_pruning_reports_side_loss() -> None:
    result = compare_selection([_a("left"), _a("right"), _a("unknown")], [1, 2])
    assert result["lost_sides"] == ["left"]
    assert result["selected_unknown_count"] == 1


def test_duplicate_or_out_of_range_selection_rejected() -> None:
    with pytest.raises(ValueError):
        compare_selection([_a("left")], [0, 0])
    with pytest.raises(ValueError):
        compare_selection([_a("left")], [1])
