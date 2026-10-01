from scripts.evaluate_quan_w3_confirmation import aggregate


def test_aggregate_separates_roadline_terrain_and_side_loss():
    rows = [
        {"predictions": {"contrast16": {"candidate_count": 2,
            "candidate_votes": [{"dominant_name": "RoadLine"},
                                {"dominant_name": "Terrain"}],
            "assessment": {"selected_original_indices": [0, 1],
                           "matched_sides": ["left", "right"],
                           "unknown_candidate_count": 0,
                           "shifted_match_count": 0}}}},
        {"predictions": {"contrast16": {"candidate_count": 0,
            "candidate_votes": [],
            "assessment": {"selected_original_indices": [],
                           "matched_sides": [],
                           "unknown_candidate_count": 0,
                           "shifted_match_count": 0}}}},
    ]
    result = aggregate(rows, "contrast16")
    assert result["two_matched_side_frames"] == 1
    assert result["zero_proposal_frames"] == 1
    assert result["selected_RoadLine"] == 1
    assert result["selected_Terrain"] == 1
    assert result["shifted_match_total"] == 0
