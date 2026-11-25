import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "carla"))
import imm_gt as g  # noqa: E402


def row(t, gap=50.0, ego=15.0, lead=5.0, scen="CCRb", inpath=None, cam=None):
    r = {"t_s": t, "gt_gap_m": gap, "gt_speed_mps": ego, "lead_speed_mps": lead, "scenario": scen}
    if inpath is not None:
        r["hazard_inpath"] = inpath
    if cam is not None:
        r["hazard_cam"] = cam
    return r


def test_t_collision():
    rows = [row(0.0), row(0.1), row(4.2)]
    assert g.t_collision({"collision": True, "collision_t_s": 3.9}, rows) == 3.9
    assert g.t_collision({"collision": True}, rows) == 4.2
    assert g.t_collision({"collision": False}, rows) is None
    assert g.t_collision({}, rows) is None


def test_gt_ttc_vehicle():
    assert g.gt_ttc(row(0, gap=20, ego=15, lead=5)) == 2.0
    assert g.gt_ttc(row(0, gap=20, ego=15, lead=14.8)) is None   # closing <= 0.5
    assert g.gt_ttc(row(0, gap=None)) is None


def test_gt_ttc_ped():
    assert g.gt_ttc(row(0, gap=15, ego=10, lead=0, scen="PED", inpath=True)) == 1.5
    assert g.gt_ttc(row(0, gap=15, ego=10, lead=0, scen="PED_OBS", inpath=False)) is None


def test_in_image():
    assert g.in_image([10, 0, 0])
    assert not g.in_image([0.5, 0, 0])               # behind the x > 1 limit
    assert not g.in_image([10, 0])                    # malformed
    assert not g.in_image(None)
    # centre 10 m ahead: u = 640 - 64*y -> y = +-10 m is the image edge
    assert g.in_image([10, 9.9, 0]) and not g.in_image([10, 10.1, 0])
    assert g.in_image([10, -9.9, 0]) and not g.in_image([10, -10.1, 0])
    # v = 360 - 64*z: z = 5.6 -> v = 1.6 inside, z = 5.7 -> v < 0 outside; z = -5.5 -> 712 inside, -5.7 outside
    assert g.in_image([10, 0, 5.6]) and not g.in_image([10, 0, 5.7])
    assert g.in_image([10, 0, -5.5]) and not g.in_image([10, 0, -5.7])


def test_t_visible_with_fields():
    rows = [row(0.0, inpath=False, cam=[40, 0, 0]), row(0.1, inpath=True, cam=[40, 50, 0]),
            row(0.2, inpath=True, cam=[30, 0, 0]), row(0.3, inpath=True, cam=[25, 0, 0])]
    assert g.t_visible(rows) == 0.2


def test_t_visible_fallback():
    rows = [row(0.0, gap=120), row(0.1, gap=90), row(0.2, gap=80.0), row(0.3, gap=70)]
    assert g.t_visible(rows) == 0.2
    assert g.t_visible([row(0.0, gap=120)]) is None


def test_warnable_boundary():
    assert g.warnable(5.0, 3.0)
    assert not g.warnable(4.9, 3.0)
    assert not g.warnable(None, 1.0)
    assert not g.warnable(5.0, None)


def test_crash_by_gap_addendum_65b():
    import imm_gt
    rows = [{"t_s": 0.0, "gt_gap_m": 5.0, "scenario": "CCRb"}, {"t_s": 0.1, "gt_gap_m": 0.4, "scenario": "CCRb"},
            {"t_s": 0.2, "gt_gap_m": 0.1, "scenario": "CCRb"}]
    assert imm_gt.t_collision({"collision": False}, rows) == 0.1
    assert imm_gt.crashed({"collision": False}, rows)
    # walker beside the path at gap <= 0.5 m is not a crash
    ped = [{"t_s": 0.0, "gt_gap_m": 0.3, "scenario": "PED", "hazard_inpath": False}]
    assert not imm_gt.crashed({"collision": False}, ped)
    assert imm_gt.crashed({"collision": True}, ped)


def test_lbrake_threat_starts_at_lead_brake():
    rows = [{"t_s": 0.0, "gt_gap_m": 8.0, "scenario": "CCRb", "phase": "cruise", "hazard_inpath": True, "hazard_cam": [10, 0, -0.9]},
            {"t_s": 6.0, "gt_gap_m": 7.9, "scenario": "CCRb", "phase": "brake", "hazard_inpath": True, "hazard_cam": [10, 0, -0.9]}]
    assert g.t_visible(rows) == 6.0


def test_ped_threat_starts_at_cross():
    rows = [{"t_s": 0.0, "scenario": "PED", "phase": "approach", "hazard_inpath": False, "hazard_cam": [80, -3, 2]},
            {"t_s": 13.4, "scenario": "PED", "phase": "cross", "hazard_inpath": False, "hazard_cam": [12, -3, -0.2]},
            {"t_s": 15.2, "scenario": "PED", "phase": "cross", "hazard_inpath": True, "hazard_cam": [1.6, -0.4, -0.8]}]
    assert g.t_visible(rows) == 13.4
