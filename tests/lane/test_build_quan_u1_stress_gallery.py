"""Deterministic selection rule for the U1 synthetic stress gallery."""

from scripts.build_quan_u1_stress_gallery import choose_rows


def test_gallery_indexes_all_failures_and_fixed_controls():
    rows = [
        {"frame_index": i, "methods": {"s0b": {"matched_sides":
         ["left", "right"] if i not in (2, 7, 25) else ["left"]}}}
        for i in range(30)
    ]
    failures, controls = choose_rows(rows)
    assert [r["frame_index"] for r in failures] == [2, 7, 25]
    assert [r["frame_index"] for r in controls] == [0, 15, 29]
