"""Scene-class reference is evaluator-only and must preserve uncertainty."""

import numpy as np
import pytest

from scripts.audit_quan_semantic_proposals import vote_tags


def test_vote_tags_counts_neighbourhood_and_dominant_class():
    tags = np.array([[24, 24, 1], [24, 10, 10], [1, 10, 10]], dtype=np.uint8)
    vote = vote_tags(tags, [[1, 1]], radius=1)
    assert vote["counts"] == {"1": 2, "10": 4, "24": 3}
    assert vote["dominant_tag"] == 10


def test_vote_tags_rejects_invalid_points():
    tags = np.ones((3, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="point"):
        vote_tags(tags, [[float("nan"), 1]], radius=1)
    with pytest.raises(ValueError, match="point"):
        vote_tags(tags, [[99, 1]], radius=1)
