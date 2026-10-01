"""Fixed gallery includes negative cases and controls, not cherry-picked wins."""

from scripts.build_quan_semantic_gallery import choose_frames


def test_gallery_rule_includes_all_disagreements_and_fixed_controls():
    rows = [
        {"frame_index": 0, "candidate_votes": [{"group": "selected", "dominant_name": "RoadLine"}]},
        {"frame_index": 1, "candidate_votes": [{"group": "selected", "dominant_name": "Terrain"}]},
        {"frame_index": 2, "candidate_votes": [{"group": "rejected", "dominant_name": "RoadLine"}]},
        {"frame_index": 3, "candidate_votes": [{"group": "rejected", "dominant_name": "Terrain"}]},
    ]
    assert choose_frames(rows, controls=(0, 3)) == [0, 1, 2, 3]
