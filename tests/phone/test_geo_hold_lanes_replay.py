"""geo_hold_lanes_replay.py parity tests: empty lanes == geo_hold_replay.py, ego polygon pool, LeadHold release outside the widened ego polygon."""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "phone"))
import geo_hold_lanes_replay as M  # noqa: E402
import geo_hold_replay as G  # noqa: E402

W, H = 1280, 720
GEO = G.GeoCorridor(640.0, 326.5, 1.5)
LEFT = [(500.0, 700.0), (550.0, 550.0), (600.0, 400.0)]    # bottom -> top
RIGHT = [(780.0, 700.0), (730.0, 550.0), (680.0, 400.0)]
EGO = ([(x, y) for x, y in LEFT], [(x, y) for x, y in RIGHT])
FIELDS = "t_ns,frame_id,video_ms,track_id,cls,conf,x1,y1,x2,y2,range_m,v2m_m,ttc_s,level,is_lead,fuc_status,predicted".split(",")


def tr(i, cx, y2, rng, cls="car"):
    return {"id": i, "cls": cls, "x1": cx - 20, "y1": y2 - 40, "x2": cx + 20, "y2": y2, "range": rng}


def test_ego_polygon_beats_nearer_geo_track():
    a = tr(1, 640, 600, 30.0)     # inside the ego polygon (x 533..747 at y 600)
    b = tr(2, 450, 600, 10.0)     # outside the polygon, lateral (450-640)*1.5/273.5 = -1.04 m: inside the GeoCorridor, nearer
    assert not M.in_ego(b, EGO) and GEO.contains(b) and M.in_ego(a, EGO)
    lead, src = M.select([a, b], EGO, GEO)
    assert lead["id"] == 1 and src == M.SRC_EGO
    lead, src = M.select([a, b], None, GEO)          # no ego pair: GeoCorridor pool, nearest
    assert lead["id"] == 2 and src == M.SRC_GEO
    lead, src = M.select([b], EGO, GEO)              # ego pair but nothing inside it: GeoCorridor fallback (LeadSelector.kt:90)
    assert lead["id"] == 2 and src == M.SRC_GEO


def test_hold_release_outside_widened_ego_polygon():
    # polygon at y 600: 533.3..746.7 (width 213.3), widened by 0.5 lane width (pad 0.25 * 213.3 = 53.3 per side): 480..800
    for cx, kept in ((500, True), (780, True), (440, False), (900, False)):
        hold = M.LeadHold()
        lead, _ = M.step(hold, [tr(1, 640, 600, 30.0)], EGO, 0, GEO)
        assert lead["id"] == 1
        held_track = tr(1, cx, 600, None)            # range None: no candidate, LeadHold decides
        lead, src = M.step(hold, [held_track], EGO, 100_000_000, GEO)
        assert (lead is not None) == kept
        if kept:
            assert src == M.SRC_HELD_EGO


def test_hold_expiry_and_relation_geo_path():
    hold = M.LeadHold()
    M.step(hold, [tr(1, 640, 600, 30.0)], None, 0, GEO)
    lead, src = M.step(hold, [tr(1, 640, 600, None)], None, 1_000_000_000, GEO)
    assert lead["id"] == 1 and src == M.SRC_HELD_GEO
    lead, _ = M.step(hold, [tr(1, 640, 600, None)], None, 2_100_000_000, GEO)   # 2.1 s after the last selection
    assert lead is None
    hold = M.LeadHold()
    M.step(hold, [tr(1, 640, 600, 30.0)], None, 0, GEO)
    # lateral (1200-640)*1.5/273.5 = 3.07 m > 1.5 * 1.75: ADJACENT, released on the geo path only
    assert M.step(hold, [tr(1, 1200, 600, None)], None, 100_000_000, GEO)[0] is None


def _write_run(d: Path):
    d.mkdir(parents=True)
    frames = [
        [(1, 640, 600, 30.0)],
        [(1, 650, 600, 29.0), (2, 450, 600, 10.0)],
        [(1, 300, 600, None)],            # not a candidate: held (geo path), lateral -2.0 m < 2.6
        [(1, 1200, 600, None)],           # ADJACENT: released
        [],
        [(3, 420, 650, 12.0)],
    ]
    rows = []
    for k, fr in enumerate(frames):
        for i, cx, y2, rng in fr:
            rows.append({"t_ns": str((k * 100) * 1_000_000), "frame_id": str(k), "video_ms": str(k * 100), "track_id": str(i), "cls": "car",
                         "conf": "0.9", "x1": f"{cx - 20:.2f}", "y1": f"{y2 - 40:.2f}", "x2": f"{cx + 20:.2f}", "y2": f"{y2:.2f}",
                         "range_m": "" if rng is None else f"{rng:.3f}", "v2m_m": "", "ttc_s": "", "level": "0", "is_lead": "0",
                         "fuc_status": "", "predicted": "0"})
    with open(d / "tracks.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)
    (d / "run.json").write_text(json.dumps({"run_config": {"lead": "pc_geo"}}), encoding="utf-8")
    (d / "headless.json").write_text("{}", encoding="utf-8")


def _is_lead(p: Path):
    return [r["is_lead"] for r in csv.DictReader(open(p / "tracks.csv", newline=""))]


def test_empty_lanes_equals_geo_hold_replay(tmp_path):
    run = tmp_path / "T_x"
    _write_run(run)
    n, k = G.process_run(run, tmp_path / "ref", GEO)
    (tmp_path / "lanes").mkdir()
    st = M.process_run(run, tmp_path / "mine", GEO, W, H, tmp_path / "lanes", None)
    assert _is_lead(tmp_path / "mine") == _is_lead(tmp_path / "ref")
    assert st["lead_frames"] > 0 and st["lead_from_ego_polygon"] == 0 and k == sum(v == "1" for v in _is_lead(run.parent / "mine"))
    # everything but is_lead (and run.json, which geo_hold_replay edits) is byte-identical to the input
    assert (tmp_path / "mine" / "run.json").read_bytes() == (run / "run.json").read_bytes()
    assert (tmp_path / "mine" / "headless.json").read_bytes() == (run / "headless.json").read_bytes()
    a = [r.split(",") for r in (run / "tracks.csv").read_text().splitlines()]
    b = [r.split(",") for r in (tmp_path / "mine" / "tracks.csv").read_text().splitlines()]
    i = FIELDS.index("is_lead")
    assert [[c for j, c in enumerate(r) if j != i] for r in a] == [[c for j, c in enumerate(r) if j != i] for r in b]


def test_lanes_dir_switches_lead_to_ego_polygon(tmp_path):
    ep = "ONC_PASS_Town01_x"
    run = tmp_path / ("T_" + "ONCxPASSxTown01xx")   # re.sub(r"[^0-9A-Za-z]", "x", ep) = ONCxPASSxTown01xx
    assert M.ep_of_run(run.name, [ep]) == ep
    _write_run(run)
    ld = tmp_path / "lanes" / ep
    ld.mkdir(parents=True)
    enc = lambda ln: ";".join(f"{x:.1f}:{y:.1f}" for x, y in ln)
    with open(ld / "lanes.csv", "w", newline="") as f:
        f.write("seq,video_ms,img_w,img_h,n_lanes,lanes,vp_x,vp_y\n")
        for k in range(6):
            f.write(f"{k + 1},{k * 100},{W},{H},2,{enc(LEFT)}|{enc(RIGHT)},,\n")
    with open(ld / "metrics.csv", "w", newline="") as f:
        f.write("t_ns,lane_seq\n" + "".join(f"{k * 100_000_000},{k + 1}\n" for k in range(6)))
    st = M.process_run(run, tmp_path / "out", GEO, W, H, tmp_path / "lanes", ep)
    assert st["has_lanes"] and st["lead_from_ego_polygon"] >= 2
    flags = _is_lead(tmp_path / "out")
    assert flags[0] == "1" and flags[1] == "1" and flags[2] == "0"    # frame 1: track 1 (in polygon) beats the nearer track 2


def test_a73_layout_links_lanes_by_video_ms(tmp_path):
    """--a73-layout: lanes dir = <run name>/{lanes.csv, metrics.csv}; metrics t_ns is the phone clock, the link is video_ms."""
    run = tmp_path / "T_20261004_090054"
    _write_run(run)
    ld = tmp_path / "lanes" / run.name
    ld.mkdir(parents=True)
    enc = lambda ln: ";".join(f"{x:.1f}:{y:.1f}" for x, y in ln)
    with open(ld / "lanes.csv", "w", newline="") as f:
        f.write("seq,video_ms,img_w,img_h,n_lanes,lanes,vp_x,vp_y\n")
        for k in range(6):
            f.write(f"{k + 1},{k * 100},{W},{H},2,{enc(LEFT)}|{enc(RIGHT)},,\n")
    with open(ld / "metrics.csv", "w", newline="") as f:
        f.write("t_ns,frame_id,video_ms,lane_seq\n" + "".join(f"{999_000_000_000 + k * 7},{k + 1},{k * 100},{k + 1}\n" for k in range(6)))
    # without the flag the phone-clock t_ns never matches: no lanes used
    res, seq_of = M.load_lanes(tmp_path / "lanes", run.name)
    assert list(seq_of)[0] == 999_000_000_000
    res, seq_of = M.load_lanes(tmp_path / "lanes", run.name, True)
    assert seq_of == {k * 100_000_000: k + 1 for k in range(6)} and len(res) == 6
    st = M.process_run(run, tmp_path / "out", GEO, W, H, tmp_path / "lanes", run.name, True)
    assert st["has_lanes"] and st["lead_from_ego_polygon"] >= 2
    assert _is_lead(tmp_path / "out")[:3] == ["1", "1", "0"]
    # CLI: --a73-layout picks the episode = run folder name (the default CARLA mapping would find none: T_<safe(ep)> != run name)
    assert M.ep_of_run(run.name, [run.name]) is None
    runs = tmp_path / "runs"
    runs.mkdir()
    _write_run(runs / run.name)
    assert M.main(["--runs", str(runs), "--lanes", str(tmp_path / "lanes"), "--out", str(tmp_path / "cli"), "--w", str(W), "--h", str(H),
                   "--cx", "640", "--cy", "326.5", "--cam-h", "1.5", "--a73-layout"]) == 0
    assert _is_lead(tmp_path / "cli" / run.name) == _is_lead(tmp_path / "out")
