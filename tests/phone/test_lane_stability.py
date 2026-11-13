import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "phone"))
from lane_stability import run_stability  # noqa: E402


def _lane(x_bottom: float, y_top: float, h: int = 1080) -> str:
    pts = [(x_bottom + 0.2 * (h - y), y) for y in range(h - 10, int(y_top) - 1, -20)]
    return ";".join(f"{x:.1f}:{y:.1f}" for x, y in pts)


def _write(tmp: Path, results: list[str]) -> Path:
    run = tmp / "run"
    run.mkdir()
    with open(run / "lanes.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["seq", "video_ms", "img_w", "img_h", "n_lanes", "lanes"])
        for i, s in enumerate(results):
            wr.writerow([i + 1, i * 100, 1920, 1080, s.count("|") + 1 if s else 0, s])
    return run


def test_loss_and_far_jump(tmp_path):
    left, right = _lane(700, 600), _lane(1300, 600)
    right_short = _lane(1300, 700)
    run = _write(tmp_path, [f"{left}|{right}", right, f"{left}|{right_short}", f"{left}|{right}"])
    r = run_stability(run, 0.17)
    assert r["pairs"] == 3
    # left: present in 1 and 3 -> lost once (1 -> 2) out of 2 "had" pairs (1 -> 2, 3 -> 4)
    assert r["loss_left"] == 0.5
    # right always present: no loss; far end 600 -> 600 -> ~700 -> 600: jumps 0, ~100, ~100
    assert r["loss_right"] == 0.0
    assert r["far_jump_right_share_gt40px"] == 2 / 3
