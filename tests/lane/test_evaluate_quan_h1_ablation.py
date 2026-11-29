"""H1 style candidate uses single-line proxy only for style scoring."""

from __future__ import annotations

from scripts.evaluate_quan_h1_ablation import summarize_h1


def test_h1_proxy_summary_excludes_double_style_but_keeps_unknown() -> None:
    rows = [
        {"metadata": {"style": "dashed", "color": "white", "multiplicity": "single"},
         "h0_detector": {"style": "solid", "color": "white"},
         "h1_detector": {"style": "unknown", "color": "unknown"},
         "h0_oracle": {"style": "solid", "color": "white"},
         "h1_oracle": {"style": "dashed", "color": "white"}},
        {"metadata": {"style": "unknown", "color": "yellow", "multiplicity": "double"},
         "h0_detector": {"style": "solid", "color": "white"},
         "h1_detector": {"style": "solid", "color": "yellow"},
         "h0_oracle": {"style": "solid", "color": "white"},
         "h1_oracle": {"style": "solid", "color": "yellow"}},
    ]
    result = summarize_h1(rows)
    assert result["frames"] == 2
    assert result["single_style_proxy_frames"] == 1
    assert result["double_style_excluded_frames"] == 1
    assert result["h1_oracle"]["style_proxy_match"] == 1
    assert result["h1_detector"]["style_unknown"] == 1
    assert result["h1_oracle"]["color_proxy_match"] == 2
    assert result["human_verified"] is False
