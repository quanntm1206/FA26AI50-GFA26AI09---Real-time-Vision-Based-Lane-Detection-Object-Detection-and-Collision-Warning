"""R3 gallery selection is deterministic and includes controls, not just errors."""

from __future__ import annotations

from scripts.build_quan_r3_failure_gallery import select_cases


def _row(sample: str, label: bool, score: float | None) -> dict:
    return {"sample_id": sample, "scenario": "curve_a", "side": "right", "weather": "clear_noon",
            "image_path": f"/frozen/{sample}.png", "image_sha256": "a" * 64,
            "ground_truth_signed_intrusion_m": -0.2,
            "early_eval": True, "early_label": label,
            "reason_codes": [],
            "early_scores": {"one_frame": score, "causal_trend": score}}


def test_r3_gallery_selection_is_stable_and_includes_true_alerts() -> None:
    rows = [_row("a", False, 0.2), _row("b", True, 0.2), _row("c", True, None),
            _row("d", False, 0.2)]
    thresholds = {"one_frame": 0.0, "causal_trend": 0.0}
    a = select_cases(rows, thresholds, max_per_scenario_category=1)
    b = select_cases(list(reversed(rows)), thresholds, max_per_scenario_category=1)
    assert a == b
    categories = {r["category"] for r in a}
    assert "one_frame_false_alert" in categories
    assert "one_frame_true_alert" in categories
    assert "one_frame_miss" in categories
