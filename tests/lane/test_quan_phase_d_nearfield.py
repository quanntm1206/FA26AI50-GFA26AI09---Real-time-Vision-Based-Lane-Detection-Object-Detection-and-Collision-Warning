"""Safety and geometry boundaries for the frozen Phase D development variants."""

import pytest

from scripts.evaluate_quan_phase_d_nearfield import (
    POLICY, continued_intrusion, gap_bin, local_fit, summarize,
)


FOOTPRINT = [[-1.85, -0.9], [-1.85, 0.9], [1.85, -0.9], [1.85, 0.9]]


def test_straight_continuation_reaches_footprint_without_gt_input() -> None:
    observed = [[5 + i * 0.25, 1.75, 0.0] for i in range(33)]
    fit, reasons = local_fit(observed, -1.85)
    assert reasons == [] and fit is not None
    assert continued_intrusion(fit, observed, FOOTPRINT, "left") == pytest.approx(-0.85, abs=1e-6)


def test_gap_and_unstable_curve_abstain() -> None:
    too_far = [[7 + i * 0.25, 1.75] for i in range(33)]
    assert local_fit(too_far, -1.85)[1] == ["CONTINUATION_GAP_EXCEEDS_LIMIT"]
    unstable = [[5 + i * 0.25, 1.75 + (0.7 if i % 2 else -0.7)] for i in range(33)]
    assert local_fit(unstable, -1.85)[1] == ["UNSTABLE_FIT_RESIDUAL"]


def test_abstained_positive_counts_as_fn_and_conditional_error_stays_null() -> None:
    row = {"ground_truth_intrusion_m": 0.20, "variants": {"D2": {"intrusion_m": None, "uncertainty_proxy_m": 0.11}}}
    result = summarize([row], "D2")
    assert result["coverage"] == 0
    assert result["crossing_fn"] == 1
    assert result["mae_m"] is None
    assert result["false_positive_urgent_diagnostic_count"] == 0


def test_gap_bins_and_warning_policy_locked() -> None:
    assert gap_bin({"extrapolation_gap_m": None}) == "none"
    assert gap_bin({"extrapolation_gap_m": 6.5}) == "6_8m"
    assert POLICY["d2_max_uncertainty_proxy_m"] == 0.10
