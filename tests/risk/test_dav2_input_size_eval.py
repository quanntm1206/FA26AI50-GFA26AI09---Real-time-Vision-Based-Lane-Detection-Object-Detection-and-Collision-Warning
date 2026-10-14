from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]


def _load():
    path = REPO / "scripts/risk/dav2_input_size_eval.py"
    spec = importlib.util.spec_from_file_location("dav2_input_size_eval", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_parse_object_label_and_gt_matches_range_eval():
    mod = _load()
    kre_path = REPO / "scripts/risk/kitti_range_eval.py"
    kre_spec = importlib.util.spec_from_file_location("kitti_range_eval", kre_path)
    kre = importlib.util.module_from_spec(kre_spec)
    assert kre_spec.loader is not None
    kre_spec.loader.exec_module(kre)

    # type truncated occluded alpha x1 y1 x2 y2 h w l x y z ry
    line = "Car 0.1 0 1.5 100 150 200 250 1.5 1.6 4.0 0.0 1.0 10.8 0.0"
    obj = mod.parse_object_label_line(line)
    assert obj is not None
    assert obj["type"] == "Car"
    assert obj["truncated"] == pytest.approx(0.1)
    assert obj["occluded"] == 0
    assert obj["bbox"] == (100.0, 150.0, 200.0, 250.0)
    assert obj["box_h"] == pytest.approx(100.0)
    expected = kre.gt_longitudinal_m(1.5, 1.6, 4.0, 0.0, 1.0, 10.8, 0.0)
    assert obj["gt_longitudinal_m"] == pytest.approx(expected)
    assert mod.gt_longitudinal_m(1.5, 1.6, 4.0, 0.0, 1.0, 10.8, 0.0) == pytest.approx(expected)
    assert mod.parse_object_label_line("DontCare -1 -1 0 0 0 1 1 0 0 0 0 0 0 0") is None


def test_eligibility_filters():
    mod = _load()
    base = {
        "type": "Car",
        "truncated": 0.2,
        "occluded": 1,
        "box_h": 30.0,
        "gt_longitudinal_m": 20.0,
    }
    assert mod.is_eligible(base) is True
    assert mod.is_eligible({**base, "type": "Pedestrian"}) is False
    assert mod.is_eligible({**base, "truncated": 0.31}) is False
    assert mod.is_eligible({**base, "occluded": 2}) is False
    assert mod.is_eligible({**base, "box_h": 24.0}) is False
    assert mod.is_eligible({**base, "gt_longitudinal_m": 1.5}) is False
    assert mod.is_eligible({**base, "gt_longitudinal_m": 81.0}) is False
    assert mod.is_eligible({**base, "type": "Van", "gt_longitudinal_m": 2.0}) is True
    assert mod.is_eligible({**base, "type": "Truck", "gt_longitudinal_m": 80.0}) is True


def test_box_core_median_central_50():
    mod = _load()
    # 8x8 depth; box (0,0)-(8,8) → core (2,2)-(6,6)
    depth = np.arange(64, dtype=np.float32).reshape(8, 8)
    med = mod.box_core_median(depth, (0.0, 0.0, 8.0, 8.0))
    core = depth[2:6, 2:6]
    assert med == pytest.approx(float(np.median(core)))
    # Constant patch
    depth2 = np.full((40, 40), 12.5, dtype=np.float32)
    assert mod.box_core_median(depth2, (4.0, 4.0, 36.0, 36.0)) == pytest.approx(12.5)


def test_selection_latency_constraint_and_ties():
    mod = _load()
    candidates = [(644, 364), (644, 196), (868, 266), (1218, 364)]
    metrics = {
        "644x364": {"absrel_p50": 0.20, "latency_p50": 10.0},
        "644x196": {"absrel_p50": 0.10, "latency_p50": 20.0},  # over 1.5x → ineligible
        "868x266": {"absrel_p50": 0.12, "latency_p50": 12.0},
        "1218x364": {"absrel_p50": 0.12, "latency_p50": 11.0},  # tie AbsRel → lower latency wins
    }
    sel = mod.select_size(candidates, metrics, baseline_wh=(644, 364))
    assert sel["selected"] == "1218x364"
    assert sel["latency_budget"] == pytest.approx(15.0)
    eligible = {r["size"]: r["eligible"] for r in sel["table"]}
    assert eligible["644x196"] is False
    assert eligible["1218x364"] is True

    # Pure AbsRel winner within budget
    metrics2 = {
        "644x364": {"absrel_p50": 0.20, "latency_p50": 10.0},
        "644x196": {"absrel_p50": 0.05, "latency_p50": 9.0},
        "868x266": {"absrel_p50": 0.15, "latency_p50": 11.0},
        "1218x364": {"absrel_p50": 0.18, "latency_p50": 14.0},
    }
    sel2 = mod.select_size(candidates, metrics2, baseline_wh=(644, 364))
    assert sel2["selected"] == "644x196"


def test_gate_evaluation_go_nogo():
    mod = _load()
    baseline = {"absrel_p50": 0.20, "delta1": 0.90}
    # 25% relative improvement, delta1 not worse
    good = {"absrel_p50": 0.15, "delta1": 0.90}
    gate = mod.evaluate_gate(baseline, good)
    assert gate["decision"] == "GO"
    assert gate["absrel_p50_relative_improvement"] == pytest.approx(0.25)
    assert gate["delta1_ok"] is True

    # improvement too small
    bad_abs = {"absrel_p50": 0.18, "delta1": 0.95}
    assert mod.evaluate_gate(baseline, bad_abs)["decision"] == "NO-GO"

    # delta1 worse beyond slack
    bad_d1 = {"absrel_p50": 0.10, "delta1": 0.88}  # 0.88 < 0.90 - 0.01
    assert mod.evaluate_gate(baseline, bad_d1)["decision"] == "NO-GO"

    # exactly at thresholds
    edge = {"absrel_p50": 0.16, "delta1": 0.89}  # improve=0.20, d1=baseline-0.01
    assert mod.evaluate_gate(baseline, edge)["decision"] == "GO"


def test_day_split_wrapper_on_synthetic_calib_rows():
    mod = _load()

    def fake_day_split(rows, *, seed=17, holdout_fraction=0.1):
        # Mimic geodepth: largest→train/holdout, second→val
        from collections import Counter
        import random

        frame_key = {}
        for r in rows:
            frame_key.setdefault(r["sample_id"], (r["calib_key"], float(r["fx"])))
        sizes = Counter(k for k, _ in frame_key.values())
        ordered = sorted(sizes, key=lambda k: (-sizes[k], k))
        fx_of = {k: fx for k, fx in frame_key.values()}
        group = {k: f"g{i}_fx{fx_of[k]:.2f}" for i, k in enumerate(ordered)}
        train_ids = sorted(s for s, (k, _) in frame_key.items() if k == ordered[0])
        holdout = set(random.Random(seed).sample(train_ids, k=int(len(train_ids) * holdout_fraction)))
        out = {}
        for sid, (k, _) in frame_key.items():
            if k == ordered[0]:
                split = "holdout" if sid in holdout else "train"
            elif len(ordered) > 1 and k == ordered[1]:
                split = "val"
            else:
                split = "test"
            out[sid] = (split, group[k])
        return out

    rows = []
    for i in range(100):
        rows.append({"sample_id": f"{i:06d}", "calib_key": "A", "fx": 721.5})
    for i in range(100, 130):
        rows.append({"sample_id": f"{i:06d}", "calib_key": "B", "fx": 707.0})
    for i in range(130, 140):
        rows.append({"sample_id": f"{i:06d}", "calib_key": "C", "fx": 718.0})

    result = mod.day_split_from_calib_rows(rows, day_split_fn=fake_day_split)
    assert result["counts"]["dev"] == 10
    assert result["counts"]["test"] == 30
    assert len(result["dev"]) == 10
    assert len(result["test"]) == 30
    assert set(result["dev"]).isdisjoint(result["test"])
    # group fx values present
    fxs = {g["fx"] for g in result["groups"].values()}
    assert 721.5 in fxs and 707.0 in fxs


def test_compute_metrics_signed_log_and_delta1():
    mod = _load()
    pairs = [
        {"pred": 12.0, "gt": 10.0, "type": "Car"},  # absrel 0.2, ratio 1.2 → d1
        {"pred": 20.0, "gt": 20.0, "type": "Car"},
        {"pred": 30.0, "gt": 20.0, "type": "Van"},  # absrel 0.5, ratio 1.5 → not d1
    ]
    m = mod.compute_metrics(pairs)
    assert m["n"] == 3
    assert m["absrel_mean"] == pytest.approx(round((0.2 + 0.0 + 0.5) / 3, 6))
    assert m["delta1"] == pytest.approx(round(2.0 / 3.0, 6))
    assert m["signed_median_log_ratio"] == pytest.approx(
        round(float(np.median([math.log(12 / 10), math.log(1.0), math.log(30 / 20)])), 6)
    )
    assert m["by_class"]["Car"]["n"] == 2


def test_help_smoke():
    mod = _load()
    with pytest.raises(SystemExit) as ei:
        mod.main(["--help"])
    assert ei.value.code == 0
