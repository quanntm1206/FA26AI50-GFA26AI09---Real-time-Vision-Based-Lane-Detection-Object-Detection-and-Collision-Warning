"""Bounded dynamic paint capture validates inputs and reports visible depth only."""

import numpy as np
import pytest

from scripts.capture_quan_carla_roadline_dynamic import (
    summarize_mask_depth, validate_plan, validate_seed,
)


def test_dynamic_plan_rejects_unbounded_or_invalid_runs() -> None:
    assert validate_plan(30, 500_000_000, 600, "left", "cross") == "left__cross"
    with pytest.raises(ValueError):
        validate_plan(76, 500_000_000, 600, "left", "cross")
    with pytest.raises(ValueError):
        validate_plan(30, 500_000_000, 600, "centre", "cross")


def test_seed_is_explicit_and_bounded() -> None:
    assert validate_seed(201) == 201
    assert validate_seed(317) == 317
    for bad in (-1, True, 2**31, "317"):
        with pytest.raises(ValueError):
            validate_seed(bad)


def test_summary_uses_mask_only_and_counts_near_zone() -> None:
    mask = np.zeros((6, 4), dtype=bool)
    mask[1, 0] = True
    mask[5, 3] = True
    depth = np.full((6, 4), 1000.0)
    depth[1, 0] = 8.0
    depth[5, 3] = 3.0
    assert summarize_mask_depth(mask, depth) == {
        "roadline_pixels": 2,
        "roadline_near_pixels": 1,
        "valid_roadline_depth_pixels": 2,
        "roadline_depth_m_min": 3.0,
        "roadline_depth_m_median": 5.5,
        "roadline_depth_m_max": 8.0,
    }


def test_summary_abstains_when_mask_or_depth_missing() -> None:
    mask = np.zeros((3, 3), dtype=bool)
    depth = np.ones((3, 3), dtype=float)
    result = summarize_mask_depth(mask, depth)
    assert result["roadline_pixels"] == 0
    assert result["roadline_depth_m_median"] is None
    mask[2, 1] = True
    depth[2, 1] = np.nan
    assert summarize_mask_depth(mask, depth)["valid_roadline_depth_pixels"] == 0
