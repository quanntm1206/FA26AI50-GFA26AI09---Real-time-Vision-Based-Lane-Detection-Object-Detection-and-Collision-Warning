import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "phone"))
import geo_hold_replay as g  # noqa: E402

GEO = g.GeoCorridor(582.0, 437.0, 1.22)


def tr(i, x1, x2, y2, rng, cls="car"):
    return {"id": i, "cls": cls, "conf": 0.9, "x1": x1, "y1": y2 - 50, "x2": x2, "y2": y2, "range": rng}


def test_lateral_m_hand_computed():
    # (bottomCenterX - cx) * camH / (bottomY - horizonY)
    assert abs(GEO.lateral_m(tr(1, 582, 582, 637, 10)) - 0.0) < 1e-9
    assert abs(GEO.lateral_m(tr(1, 700, 800, 537, 10)) - (750 - 582) * 1.22 / 100) < 1e-9  # 2.0496
    assert abs(GEO.lateral_m(tr(1, 100, 200, 837, 10)) - (150 - 582) * 1.22 / 400) < 1e-9  # -1.3176
    assert GEO.lateral_m(tr(1, 0, 10, 438, 10)) is None  # dy <= 1


def test_select_closest_in_corridor_and_none():
    a, b = tr(1, 560, 604, 637, 20), tr(2, 565, 599, 637, 12)
    far = tr(3, 900, 1000, 637, 5)  # lateral 3.9 m, outside
    assert g.select([a, b, far], GEO)["id"] == 2
    assert g.select([far], GEO) is None
    assert g.select([tr(4, 560, 604, 637, None)], GEO) is None
    assert g.select([tr(5, 560, 604, 637, 5, cls="train")], GEO) is None


def test_hold_keeps_then_releases_adjacent():
    rel = lambda t: ("ADJACENT" if (lat := GEO.lateral_m(t)) is not None and abs(lat) > 1.5 * 1.75 else None)  # noqa: E731
    h = g.LeadHold()
    assert h.update(g.select([tr(1, 560, 604, 637, 10)], GEO), [tr(1, 560, 604, 637, 10)], 0, rel)["id"] == 1
    # lateral 2.0 m: out of the corridor (1.75) but within 1.5 * 1.75 = 2.625 -> held
    out = tr(1, 700, 800, 537, 10)
    assert abs(GEO.lateral_m(out)) > 1.75 and abs(GEO.lateral_m(out)) <= 2.625
    assert h.update(g.select([out], GEO), [out], 100_000_000, rel)["id"] == 1
    # lateral > 2.625 m -> released
    far = tr(1, 1100, 1200, 637, 10)  # lateral 3.46 m
    assert abs(GEO.lateral_m(far)) > 2.625
    assert h.update(g.select([far], GEO), [far], 200_000_000, rel) is None
    assert h.update(None, [far], 300_000_000, rel) is None


def test_cli_only_is_lead_changes(tmp_path):
    run = tmp_path / "runs" / "r1"
    run.mkdir(parents=True)
    fields = ["video_ms", "track_id", "cls", "conf", "x1", "y1", "x2", "y2", "range_m", "is_lead", "level"]
    rows = [
        [0, 1, "car", 0.9, 560, 587, 604, 637, 10, 1, 0],
        [0, 2, "car", 0.9, 900, 587, 1000, 637, 5, 1, 0],
        [100, 1, "car", 0.9, 700, 487, 800, 537, 10, 0, 1],
        [100, 2, "car", 0.9, 900, 587, 1000, 637, 5, 1, 0],
    ]
    with open(run / "tracks.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields)
        w.writerows(rows)
    (run / "headless.json").write_text('{"image_w": 1164}')
    (run / "run.json").write_text(json.dumps({"run_config": {"lead": "app", "x": 1}}))
    out = tmp_path / "out"
    assert g.main(["--runs", str(tmp_path / "runs"), "--out", str(out), "--w", "1164", "--h", "874", "--cx", "582", "--cy", "437",
                   "--cam-h", "1.22"]) == 0
    o = out / "r1"
    new = list(csv.DictReader(open(o / "tracks.csv", newline="")))
    old = list(csv.DictReader(open(run / "tracks.csv", newline="")))
    assert [r["is_lead"] for r in new] == ["1", "0", "1", "0"]  # frame 2: track 1 held (lateral 2.05 m)
    for a, b in zip(old, new):
        assert {k: v for k, v in a.items() if k != "is_lead"} == {k: v for k, v in b.items() if k != "is_lead"}
    assert (o / "headless.json").read_text() == '{"image_w": 1164}'
    rj = json.loads((o / "run.json").read_text())
    assert rj["run_config"] == {"lead": "geo_hold_replay", "x": 1}
