from scripts.track_quan_multiview_boundary import cluster_candidates, track_episode


def _candidate(y, view):
    return {"y_at_vehicle_center_m": y, "slope": 0.0, "view": view}


def _row(index, candidates):
    return {"sample_id": f"e__f{index:03d}", "episode_id": "e", "frame_index": index,
            "side": "right", "side_label": "unknown", "candidates": candidates}


def test_clusters_duplicate_dash_fragments_without_crossing_claim():
    clusters = cluster_candidates([_candidate(1.5, "third"), _candidate(1.53, "third"),
                                   _candidate(1.54, "front_oblique")])
    assert len(clusters) == 1
    assert clusters[0]["views"] == ["front_oblique", "third"]


def test_causal_track_requires_anchor_and_expires_after_gap():
    rows = [_row(0, [_candidate(1.5, "third"), _candidate(1.52, "front_oblique")]),
            _row(1, [_candidate(1.45, "rear_oblique")])]
    rows += [_row(i, []) for i in range(2, 8)]
    result = track_episode(rows)
    assert result[0]["status"] == "anchor_two_view"
    assert result[1]["status"] == "tracked_single_view"
    assert not result[-1]["identity_observed"]


def test_single_view_cannot_initialize_identity():
    assert track_episode([_row(0, [_candidate(1.5, "third")])])[0]["status"] == "unknown_no_anchor"
