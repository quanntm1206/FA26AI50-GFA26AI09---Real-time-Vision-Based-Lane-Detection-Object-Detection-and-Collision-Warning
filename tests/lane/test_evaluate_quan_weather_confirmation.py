"""Weather gate is explicit and does not reinterpret missing reference."""

from scripts.evaluate_quan_weather_confirmation import weather_gate


def test_weather_gate_requires_reference_and_two_sides_and_shift_control():
    limit = {"weather_two_side_frames_min_if_captured": 25,
             "reference_ready_frames_required_if_weather": 30,
             "shifted_match_total_max": 0}
    assert weather_gate(30, {"two_matched_side_frames": 25,
                             "shifted_match_total": 0}, limit) is True
    assert weather_gate(29, {"two_matched_side_frames": 30,
                             "shifted_match_total": 0}, limit) is False
    assert weather_gate(30, {"two_matched_side_frames": 24,
                             "shifted_match_total": 0}, limit) is False
