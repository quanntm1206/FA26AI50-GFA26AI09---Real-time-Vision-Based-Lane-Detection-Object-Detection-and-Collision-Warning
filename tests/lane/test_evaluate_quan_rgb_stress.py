"""Stress evaluator reports coverage and scene class separately."""

from scripts.evaluate_quan_rgb_stress import summarize_condition_rows


def test_summary_separates_side_match_from_scene_class():
    rows = [
        {"methods": {"s0b": {"matched_sides": ["left", "right"],
                              "unknown_candidate_count": 0,
                              "duplicate_side_candidate_count": 0,
                              "shifted_match_count": 0,
                              "selected_original_indices": [0, 1]}},
         "candidate_votes": [{"dominant_name": "RoadLine"},
                             {"dominant_name": "Terrain"}]},
        {"methods": {"s0b": {"matched_sides": ["right"],
                              "unknown_candidate_count": 1,
                              "duplicate_side_candidate_count": 0,
                              "shifted_match_count": 0,
                              "selected_original_indices": [0]}},
         "candidate_votes": [{"dominant_name": "RoadLine"}]},
    ]
    result = summarize_condition_rows(rows, "s0b")
    assert result["two_matched_side_frames"] == 1
    assert result["selected_RoadLine"] == 2
    assert result["selected_Terrain"] == 1
    assert result["unknown_candidate_total"] == 1
