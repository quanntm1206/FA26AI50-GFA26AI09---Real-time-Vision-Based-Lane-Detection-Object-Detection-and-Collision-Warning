import pytest

from adas_baselines.lane.legal import (
    BoundaryGroup,
    LaneLegalFrame,
    LaneLegalValidationError,
    LaneMarking,
    classify_lane_warning,
    derive_legal_decision,
)


def marking(
    marking_id: str,
    group_id: str,
    *,
    color: str,
    style: str,
) -> LaneMarking:
    return LaneMarking(
        marking_id=marking_id,
        boundary_group_id=group_id,
        polyline_px=((100.0, 500.0), (120.0, 300.0), (140.0, 180.0)),
        color=color,
        style=style,
        occluded=False,
        truncated=False,
        review_status="approved",
    )


@pytest.mark.parametrize(
    ("color", "style", "direction", "allowed", "warning"),
    [
        ("white", "solid", "same_direction_separator", False, "lane_departure"),
        ("white", "dashed", "same_direction_separator", True, "none"),
        ("yellow", "solid", "opposite_direction_divider", False, "opposite_direction"),
        ("yellow", "dashed", "opposite_direction_divider", True, "none"),
    ],
)
def test_qcvn_single_stripe_truth_table(color, style, direction, allowed, warning) -> None:
    lane = marking("m1", "g1", color=color, style=style)
    group = BoundaryGroup(
        boundary_group_id="g1",
        marking_ids=("m1",),
        multiplicity="single",
        ego_relation="left_boundary",
        ego_side_marking_id="m1",
        direction_role=direction,
    )

    decision = derive_legal_decision("frame-1", group, {"m1": lane})

    assert decision.crossing_allowed_from_ego is allowed
    assert decision.warning_type == warning
    assert classify_lane_warning(decision, signed_intrusion_m=0.02) == warning
    assert classify_lane_warning(decision, signed_intrusion_m=-0.01) == "none"


def test_double_yellow_uses_style_on_ego_side() -> None:
    markings = {
        "near": marking("near", "g1", color="yellow", style="dashed"),
        "far": marking("far", "g1", color="yellow", style="solid"),
    }
    group = BoundaryGroup(
        boundary_group_id="g1",
        marking_ids=("near", "far"),
        multiplicity="double",
        ego_relation="left_boundary",
        ego_side_marking_id="near",
        direction_role="opposite_direction_divider",
    )

    allowed = derive_legal_decision("frame-1", group, markings)
    prohibited = derive_legal_decision(
        "frame-1",
        BoundaryGroup(
            boundary_group_id="g1",
            marking_ids=("near", "far"),
            multiplicity="double",
            ego_relation="left_boundary",
            ego_side_marking_id="far",
            direction_role="opposite_direction_divider",
        ),
        markings,
    )

    assert allowed.crossing_allowed_from_ego is True
    assert allowed.warning_type == "none"
    assert prohibited.crossing_allowed_from_ego is False
    assert prohibited.warning_type == "opposite_direction"


def test_unknown_context_fails_closed_without_inventing_warning() -> None:
    lane = marking("m1", "g1", color="unknown", style="unknown")
    group = BoundaryGroup("g1", ("m1",), "unknown", "other", None, "unknown")
    decision = derive_legal_decision("frame-1", group, {"m1": lane})
    assert decision.crossing_allowed_from_ego is None
    assert decision.warning_type == "unknown"
    assert classify_lane_warning(decision, signed_intrusion_m=0.4) == "unknown"


def test_frame_rejects_broken_marking_group_references() -> None:
    lane = marking("m1", "g1", color="white", style="solid")
    group = BoundaryGroup("g1", ("missing",), "single", "left_boundary", "missing", "same_direction_separator")
    with pytest.raises(LaneLegalValidationError, match="unknown marking"):
        LaneLegalFrame("frame-1", 960, 540, (lane,), (group,))


def test_optional_metric_geometry_must_stay_inside_image() -> None:
    with pytest.raises(LaneLegalValidationError, match="visible_marking_polygon_px"):
        LaneMarking(
            marking_id="m1",
            boundary_group_id="g1",
            polyline_px=((10.0, 10.0), (20.0, 20.0)),
            color="white",
            style="solid",
            occluded=False,
            truncated=False,
            review_status="approved",
            visible_marking_polygon_px=((-1.0, 10.0), (20.0, 20.0), (30.0, 10.0)),
            image_size=(100, 100),
        )
