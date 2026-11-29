"""lane_top_row.py (amendment 11): ego-pair top row of run lanes vs the CLRNet ref cache."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "phone"))
import lane_top_row as T  # noqa: E402
import score_g3_frame as G  # noqa: E402


def lane(x0, y_top):
    return ";".join(f"{x0 + (1000 - y) * 0.5:.1f}:{y:.1f}" for y in range(1000, y_top - 1, -20))


def test_gap_of_shorter_run_lanes():
    w, h = 1920, 1080
    top, _ = G.app_crop(w, h, 0.17)
    key = f"5000:{w}x{h}:{top}"
    cache = {key: lane(600, 500) + "|" + lane(1300, 520)}
    items = [{"video_ms": 5000, "img_w": w, "img_h": h, "lanes": lane(600, 640) + "|" + lane(1300, 660)},
             {"video_ms": 9000, "img_w": w, "img_h": h, "lanes": lane(600, 640)}]          # no ref: skipped
    r = T.top_rows(items, cache, 0.17, 0, 1e9)
    assert r["items"] == 2 and r["items_with_ref"] == 1 and r["paired_sides"] == 2
    assert r["gap_p50"] == 140.0 and r["run_top_p50"] == 650.0 and r["ref_top_p50"] == 510.0
