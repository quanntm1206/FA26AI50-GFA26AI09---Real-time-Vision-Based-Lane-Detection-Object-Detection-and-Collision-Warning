"""Unseen CARLA semantic diagnostic separates availability from scene class."""

from scripts.evaluate_quan_rgb_unseen import summarize_rows


def test_summary_counts_per_method_without_inventing_accuracy():
    rows = [{"votes": [{"dominant_name": "RoadLine"},
                       {"dominant_name": "Terrain"}],
             "no_pruning_indices": [0, 1], "baseline_selected_indices": [0, 1],
             "context_selected_indices": [0]},
            {"votes": [], "no_pruning_indices": [],
             "baseline_selected_indices": [], "context_selected_indices": []}]
    result = summarize_rows(rows)
    assert result["context"]["RoadLine"] == 1
    assert result["context"]["Terrain"] == 0
    assert result["context"]["frames_with_two_candidates"] == 0
    assert result["no_pruning"]["frames_with_two_candidates"] == 1
