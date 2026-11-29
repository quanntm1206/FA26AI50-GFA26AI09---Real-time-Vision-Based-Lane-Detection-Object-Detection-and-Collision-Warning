from scripts.build_quan_w3_gallery import choose_frames


def test_all_failures_and_fixed_controls_included():
    rows = [{"frame_index": index,
             "predictions": {"contrast16": {"assessment": {
                 "matched_sides": ["left", "right"] if index not in (4, 11, 27)
                 else ["left"]}}}}
            for index in range(30)]
    assert choose_frames(rows) == [0, 4, 11, 15, 27, 29]
