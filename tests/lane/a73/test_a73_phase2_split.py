import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "a73_phase2_split", Path(__file__).resolve().parents[3] / "scripts/lane/a73_phase2_split.py"
)
split = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(split)


def row(source, session, ms):
    return {"source": source, "session": session, "video_ms": str(ms), "frame_file": f"{session}/{ms}.jpg",
            "reason": "night" if source == "dashcam" else "grid", "speed_kmh": "50" if source == "A73" else ""}


def test_selected_a73_block_embargoes_adjacent_full_minute_blocks():
    rows = [row("A73", "20261004_082052", t * 1000) for t in (0, 59, 60, 119, 120, 180)]
    groups = split.group_rows(rows, [])
    selected = {"A73:20261004_082052:1"}
    roles = split.assign_roles(groups, selected)
    assert [roles[split.group_id(r)] for r in rows] == ["embargo", "embargo", "eval", "eval", "embargo", "pool"]


def test_selected_dashcam_clip_embargoes_neighboring_files():
    rows = [row("dashcam", f"VID_{i:03d}", 5000) for i in (9, 10, 11, 12)]
    groups = split.group_rows(rows, [])
    roles = split.assign_roles(groups, {"dashcam:VID_010"})
    assert [roles[split.group_id(r)] for r in rows] == ["embargo", "eval", "embargo", "pool"]


def test_visual_exclusion_is_quarantined_not_finetune_pool():
    rows = [row("dashcam", "VID_100", 5000), row("dashcam", "VID_101", 5000)]
    groups = split.group_rows(rows, [])
    roles = split.assign_roles(groups, set(), {"dashcam:VID_101"})
    assert roles["dashcam:VID_100"] == "pool"
    assert roles["dashcam:VID_101"] == "quarantine"


def test_priority_intersection_uses_video_time_not_row_order():
    rows = [row("A73", "20261004_082052", 61000), row("A73", "20261004_082052", 59000)]
    segments = [{"session": "20261004_082052", "t_start_s": "60", "t_end_s": "70"}]
    groups = split.group_rows(rows, segments)
    assert groups["A73:20261004_082052:1"]["priority_frames"] == 1
    assert groups["A73:20261004_082052:0"]["priority_frames"] == 0
