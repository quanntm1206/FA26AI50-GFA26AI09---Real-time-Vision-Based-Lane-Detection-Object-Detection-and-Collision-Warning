from scripts.build_quan_x_gallery import choose_frames


def test_gallery_uses_all_failures_and_fixed_controls():
    rows = [{"frame_index": i, "methods": {"nearest_center": {
        "matched_sides": ["left", "right"] if i not in (4, 8, 26) else ["left"]}}}
        for i in range(30)]
    assert choose_frames(rows) == [0, 4, 8, 15, 26, 29]
