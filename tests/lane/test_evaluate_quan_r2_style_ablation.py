"""R2 paired style diagnostic must preserve unknown and simulator-only labels."""

from __future__ import annotations

from scripts.evaluate_quan_r2_style_ablation import select_balanced_frames, summarize_pairs


def test_select_balanced_frames_uses_same_schedule_per_episode() -> None:
    rows = [{"episode_id": episode, "frame_index": frame, "sample_id": f"{episode}_{frame}"}
            for episode in ("a", "b") for frame in range(75)]
    selected = select_balanced_frames(rows)
    assert len(selected) == 20
    assert [r["frame_index"] for r in selected if r["episode_id"] == "a"] == list(range(0, 75, 8))
    assert [r["frame_index"] for r in selected if r["episode_id"] == "b"] == list(range(0, 75, 8))


def test_paired_summary_keeps_unknown_and_proxy_denominator() -> None:
    pairs = [{"scenario": "curve", "side": "left", "metadata_style": "dashed", "metadata_color": "yellow",
              "detector": {"style": "unknown", "color": "unknown"},
              "oracle": {"style": "dashed", "color": "yellow"}},
             {"scenario": "curve", "side": "left", "metadata_style": "solid", "metadata_color": "white",
              "detector": {"style": "solid", "color": "white"},
              "oracle": {"style": "unknown", "color": "unknown"}}]
    result = summarize_pairs(pairs)
    assert result["frames"] == 2
    assert result["human_verified"] is False
    assert result["detector"]["style_proxy_match"] == 1
    assert result["oracle"]["style_proxy_match"] == 1
    assert result["detector"]["style_unknown"] == 1
    assert result["oracle"]["style_unknown"] == 1
