"""Run: python -m pytest tests/test_confirm_logic.py  (some tests need sklearn: skipped without it)"""

import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dtt.config import load_config
from dtt.confirm import (
    carla_boxes,
    check_secondary_sequences,
    decide_gates,
    git_guard,
    load_frozen_cand,
    min_hamming,
    pair_hamming,
)
from dtt.metrics import bootstrap_diff_clustered, bootstrap_mean_clustered

THR = dict(
    G2=dict(g2_min_improvement=0.005),
    G3=dict(g3_min_folds=2),
    G4=dict(g4_rc_ratio_max=1.1),
    G5=dict(g5_ttc_mae_margin_s=0.05),
    G6=dict(g6_p95_ms_per_object=1.0),
)
GOOD = dict(
    delta=dict(est=-0.01, lo=-0.015, hi=-0.005),
    lodo_wins=3,
    rc_cand=0.10,
    rc_v2m=0.10,
    ttc_mae_cand_dd=1.0,
    ttc_mae_v2m_dd=1.0,
    ttc_mae_cand_sc=1.0,
    p95_ms=0.5,
    g_minus_v2m_hi=0.001,
)


def test_all_gates_pass():
    d = decide_gates(GOOD, THR)
    assert (
        set(d["gates"].values()) == {"PASS"}
        and d["recommendation"] == "CAND"
        and d["flags"] == []
    )


def test_g5_fail_is_split_architecture_only_if_scale_change_ok():
    r = dict(GOOD, ttc_mae_cand_dd=1.5, ttc_mae_cand_sc=1.0)
    d = decide_gates(r, THR)
    assert (
        d["gates"]["G5"] == "FAIL"
        and d["recommendation"] == "CAND (distance) + scale-change TTC"
        and d["flags"]
    )
    d = decide_gates(dict(r, ttc_mae_cand_sc=1.5), THR)
    assert d["recommendation"] == "V2-M"  # G - V2-M upper CI 0.001 is not < 0


def test_g1_fail_falls_back_to_geometry():
    d = decide_gates(
        dict(GOOD, delta=dict(est=-0.01, lo=-0.02, hi=0.001), g_minus_v2m_hi=-0.002),
        THR,
    )
    assert (
        d["gates"]["G1"] == "FAIL"
        and d["gates"]["G2"] == "PASS"
        and d["recommendation"] == "G"
    )


def test_missing_lodo_is_not_evaluated_and_blocks_cand():
    d = decide_gates(dict(GOOD, lodo_wins=None), THR, primary_evidence="lodo")
    assert (
        d["gates"]["G3"] == "NOT EVALUATED"
        and d["recommendation"] != "CAND"
        and len(d["flags"]) == 2
    )
    assert decide_gates(dict(GOOD, p95_ms=1.2), THR)["gates"]["G6"] == "FAIL"
    assert (
        decide_gates(dict(GOOD, delta=dict(est=-0.004, lo=-0.01, hi=-0.001)), THR)[
            "gates"
        ]["G2"]
        == "FAIL"
    )


def test_clustered_bootstrap_toy():
    cl = np.repeat(np.arange(50), 4)
    a = np.full(200, 0.05)
    b = np.full(200, 0.08)
    d = bootstrap_diff_clustered(a, b, cl, 400, 1)
    assert abs(d["est"] + 0.03) < 1e-12 and d["hi"] < 0
    rng = np.random.RandomState(0)
    x = np.repeat(
        rng.randn(50), 4
    )  # all objects of a cluster identical -> wide CI vs unclustered
    m = bootstrap_mean_clustered(x, cl, 500, 1)
    assert (
        m["lo"] < m["est"] < m["hi"]
        and (m["hi"] - m["lo"]) > 0.3 * 2 * 1.96 * x.std() / np.sqrt(50) * 0.5
    )


def test_hamming_helpers():
    a = np.array([[0, 0, 0, 0, 0, 0, 0, 0], [255] * 8], dtype=np.uint8)
    b = np.array([[1, 0, 0, 0, 0, 0, 0, 0], [255] * 8, [3] + [0] * 7], dtype=np.uint8)
    assert list(min_hamming(a, b)) == [1, 0]
    assert list(pair_hamming(a, b[:2])) == [1, 0]


def real_protocol():
    p = ROOT / "protocols" / "protocol_v4.json"
    if not p.exists():
        pytest.skip("protocol not written yet")
    proto = json.loads(p.read_text(encoding="utf-8"))
    if not all((ROOT / f["path"]).exists() for f in proto["cand"]["files"].values()):
        pytest.skip("CAND files missing")
    return proto


def test_cand_sha_mismatch_refuses():
    proto = real_protocol()
    pytest.importorskip("sklearn")
    cand = load_frozen_cand(proto, ROOT)  # the genuine files load
    assert cand.n_support_vectors == proto["cand"]["n_support_vectors"]
    bad = copy.deepcopy(proto)
    bad["cand"]["files"]["npz"]["sha256"] = "0" * 64
    with pytest.raises(ValueError):
        load_frozen_cand(bad, ROOT)
    bad = copy.deepcopy(proto)
    bad["cand"]["files"]["geometry"]["sha256"] = "f" * 64
    with pytest.raises(ValueError):
        load_frozen_cand(bad, ROOT)


def test_git_guard(tmp_path):
    def git(*a):
        subprocess.run(
            ["git", "-C", str(tmp_path), *a], check=True, capture_output=True
        )

    git("init")
    git("config", "user.email", "t@t")
    git("config", "user.name", "t")
    (tmp_path / "protocols").mkdir()
    (tmp_path / "src").mkdir()
    (tmp_path / "protocols" / "p.json").write_text("{}")
    (tmp_path / "src" / "a.py").write_text("x=1")
    with pytest.raises(RuntimeError):  # not committed
        git_guard(tmp_path, ["protocols", "src"], "protocols/p.json")
    git("add", ".")
    git("commit", "-m", "c")
    assert (
        len(git_guard(tmp_path, ["protocols", "src"], "protocols/p.json")["head"]) == 40
    )
    (tmp_path / "src" / "a.py").write_text("x=2")
    with pytest.raises(RuntimeError):  # dirty
        git_guard(tmp_path, ["protocols", "src"], "protocols/p.json")


def test_carla_boxes_class_mapping():
    cfg = load_config()
    rows = pd.DataFrame(
        dict(
            bbox_xyxy=[[0, 0, 10, 20]] * 3,
            det_box=[[1, 1, 9, 19], None, [1, 1, 9, 19]],
            broad_class=["car", "bicycle", "traffic light"],
            fx=700.0,
            fy=700.0,
            cx=600.0,
            cy=180.0,
            img_w=1242,
            img_h=375,
            gt_nearest_m=[10.0, 20.0, 30.0],
            camera_id=["c1", "c1", "c2"],
        )
    )
    b, z, cam, n_un = carla_boxes(rows, cfg, "gt")
    assert list(b.cls) == ["Car", "Cyclist"] and list(z) == [10.0, 20.0] and n_un == 1
    b, z, cam, n_un = carla_boxes(rows, cfg, "yolo")
    assert list(b.cls) == ["Car"] and b.x1.iloc[0] == 1


def test_lodo_fold_logic_on_synthetic_data():
    pytest.importorskip("sklearn")
    from dtt.audit import load_script

    mod15 = load_script("15_lodo.py")
    cfg = load_config()
    rng = np.random.RandomState(0)

    def objs(n, day_shift):
        z = rng.uniform(6, 50, n)
        H, fy = 1.5, 700.0
        h = fy * H / (z + 0.3) * (1 + 0.02 * rng.randn(n)) * day_shift
        w = h * rng.uniform(1.0, 2.0, n)
        df = pd.DataFrame(
            dict(
                frame=rng.choice([f"{i:06d}" for i in range(40)], n),
                type="Car",
                ycls="Car",
                dim_h=H,
                Z=z,
                z_near=z - 0.3,
                near_ok=True,
                x1=600 - w / 2,
                x2=600 + w / 2,
                y1=200.0,
                y2=200 + h,
                fx=fy,
                fy=fy,
                cx=620.0,
                cy=180.0,
                img_w=1242.0,
                img_h=375.0,
            )
        )
        for a, b in [("x1", "yx1"), ("y1", "yy1"), ("x2", "yx2"), ("y2", "yy2")]:
            df[b] = df[a]
        df["box_h"], df["box_w"] = df.y2 - df.y1, df.x2 - df.x1
        return df

    fit, vm = objs(400, 1.0), objs(120, 1.0)
    protocol = dict(
        cand=dict(
            method="S1",
            base_features="S1",
            hyperparameters=dict(C=10, epsilon=0.05, gamma="scale"),
        )
    )
    res = mod15.evaluate_fold(cfg, protocol, fit, vm, {"Car": 1.7})
    for ref in ("near", "center"):
        for boxes in ("yolo", "gt"):
            r = res[ref][boxes]
            assert set(r) == {"V2-asis", "V2-M", "G", "CAND"} and r["CAND"]["n"] == 120
            assert (
                np.isfinite(r["CAND"]["abs_rel"]["est"])
                and r["CAND"]["abs_rel"]["lo"] <= r["CAND"]["abs_rel"]["hi"]
            )
            assert "paired_vs_V2-M" in r["CAND"] and "Car" in r["CAND"]["per_class"]


LODO_GOOD = dict(
    GOOD,
    delta=dict(est=0.02, lo=0.01, hi=0.03),  # Tracking delta conflicts with the LODO one
    lodo_delta=dict(est=-0.01, lo=-0.015, hi=-0.005),
    lodo_g_minus_v2m_hi=0.001,
)


def test_lodo_primary_uses_pooled_delta_not_tracking():
    d = decide_gates(LODO_GOOD, THR, primary_evidence="lodo")
    assert set(d["gates"].values()) == {"PASS"} and d["recommendation"] == "CAND"
    assert "pooled LODO" in d["flags"][0]
    bad = dict(
        GOOD,
        delta=dict(est=-0.01, lo=-0.015, hi=-0.005),  # Tracking looks great
        lodo_delta=dict(est=-0.004, lo=-0.01, hi=0.001),
        lodo_g_minus_v2m_hi=-0.002,
    )
    d = decide_gates(bad, THR, primary_evidence="lodo")
    assert d["gates"]["G1"] == "FAIL" and d["gates"]["G2"] == "FAIL"
    assert d["recommendation"] == "G"  # pooled G - V2-M upper CI end, not the Tracking one


def test_lodo_missing_is_not_evaluated_and_no_cand():
    d = decide_gates(
        dict(LODO_GOOD, lodo_delta=None, lodo_wins=None, lodo_g_minus_v2m_hi=None),
        THR,
        primary_evidence="lodo",
    )
    assert all(d["gates"][g] == "NOT EVALUATED" for g in ("G1", "G2", "G3"))
    assert d["recommendation"] == "V2-M" and any("CAND cannot" in f for f in d["flags"])
    d = decide_gates(dict(LODO_GOOD, rc_cand=None, ttc_mae_cand_dd=None), THR, "lodo")
    assert d["gates"]["G4"] == d["gates"]["G5"] == "NOT EVALUATED"
    assert d["recommendation"] != "CAND"


def test_guard_rejects_d3_like_sequences():
    d3 = np.array([718.3351, 0, 600.3891, 44.50382, 0, 718.3351, 181.5122])
    other = np.array([721.5377, 0, 609.5593, 44.85728, 0, 721.5377, 172.854])
    p2 = {"0018": d3.copy(), "0016": other, "0099": d3 + 1e-4}
    never = ["0018", "0019"]
    check_secondary_sequences(["0016"], never, p2, d3)  # clean set passes
    with pytest.raises(ValueError, match="0018"):
        check_secondary_sequences(["0016", "0018"], never, p2, d3)
    with pytest.raises(ValueError, match="0099"):  # same calibration as D3, not in the list
        check_secondary_sequences(["0099"], never, p2, d3)


def test_protocol_secondary_set_is_clean():
    proto = real_protocol()
    cs = proto.get("confirmation_sequences", {})
    if "not_scored_for_learned_methods" not in cs:
        pytest.skip("protocol not amended yet")
    assert not set(cs["kept"]) & set(cs["not_scored_for_learned_methods"])
    assert proto["primary_evidence"] == "lodo" and proto["amendments"]


def test_pooled_lodo_diff_clusters():
    from dtt.audit import load_script

    mod15 = load_script("15_lodo.py")
    rng = np.random.RandomState(0)
    parts = []
    for k in range(3):
        fr = np.array([f"f{k}_{i}" for i in rng.randint(0, 20, 60)])
        v = rng.uniform(0.05, 0.1, 60)
        parts.append(dict(frame=fr, **{"V2-M": v, "G": v - 0.001, "CAND": v - 0.02}))
    cluster_of = {f: int(f.split("_")[1]) % 5 for p in parts for f in p["frame"]}
    out = mod15.pooled_diffs(parts, cluster_of, 300, 1)
    c = out["pooled_near_yolo"]
    assert c["n"] == 180 and c["n_clusters"] == 5 and abs(c["est"] + 0.02) < 1e-9 and c["hi"] < 0
    assert abs(out["pooled_g_minus_v2m_near_yolo"]["est"] + 0.001) < 1e-9
