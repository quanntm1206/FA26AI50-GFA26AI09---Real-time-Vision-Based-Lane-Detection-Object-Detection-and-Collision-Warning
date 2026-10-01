"""Comparator gate is explicit and does not synthesize legal/physical truth."""

from scripts.evaluate_quan_frozen_comparators import side_coverage_decision


def test_side_coverage_candidate_is_not_release_pass() -> None:
    decision = side_coverage_decision(coverage=0.8, frozen_coverage=0.0,
                                      min_coverage=0.5, min_gain=0.2)
    assert decision["development_side_coverage_pass"] is True
    assert decision["full_candidate_gate_status"] == "INCOMPLETE_FALSE_GUARDRAIL_REFERENCE"
    assert decision["warning_enabled"] is False


def test_low_coverage_fails_without_metric_fabrication() -> None:
    decision = side_coverage_decision(coverage=0.1, frozen_coverage=0.0,
                                      min_coverage=0.5, min_gain=0.2)
    assert decision["development_side_coverage_pass"] is False
    assert decision["full_candidate_gate_status"] == "FAIL_LOW_SIDE_COVERAGE"
