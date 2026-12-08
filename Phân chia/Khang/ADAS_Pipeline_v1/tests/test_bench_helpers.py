"""Pure helpers of scripts/30_bench_models.py and scripts/31_reconcile_latency.py (no GPU / model files needed)."""

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / fname)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


b = _load("bench30", "30_bench_models.py")
r = _load("recon31", "31_reconcile_latency.py")


def test_summarize_ms():
    s = b.summarize_ms([10.0] * 90 + [20.0] * 10)
    assert s["n"] == 100 and s["p50_ms"] == 10.0
    assert s["p95_ms"] == pytest.approx(20.0)
    assert s["fps_p50"] == pytest.approx(100.0)
    assert s["fps_mean"] == pytest.approx(1000.0 / 11.0)
    with pytest.raises(ValueError):
        b.summarize_ms([])


def test_get_key_and_join_accuracy(tmp_path):
    f = tmp_path / "a.json"
    f.write_text(json.dumps({"m": {"x": 0.5}}), encoding="utf-8")
    out = b.join_accuracy([("ok", str(f), "m.x"), ("bad", str(f), "m.y"), ("nofile", str(tmp_path / "n.json"), "m.x")])
    assert out[0]["value"] == 0.5 and out[0]["key"] == "m.x"
    assert out[1]["value"] is None and "KeyError" in out[1]["error"]
    assert out[2]["value"] is None and "error" in out[2]


def test_delta():
    d = b.delta(50.0, 40.0)
    assert d["abs"] == -10.0 and d["pct"] == pytest.approx(-20.0)
    assert b.delta(0.0, 1.0)["pct"] is None and b.delta(None, 1.0)["abs"] is None


def _row(cid, p50, mb, acc):
    return {"id": cid, "timing": {"p50_ms": p50, "p95_ms": p50 * 1.2, "fps_p50": 1000 / p50}, "model_file_mb": mb,
            "memory": {"peak_rss_mb": 100.0, "vram_device_delta_peak_mb": None},
            "accuracy": [{"label": "mAP50_7c, 2000 val", "file": "q.json", "key": k, "value": v} for k, v in acc]}


def test_build_deltas_and_markdown():
    rows = {"d1_ort_cpu_640_fp32": _row("d1_ort_cpu_640_fp32", 100.0, 44.0, [("fp32", 0.58)]),
            "d1_ort_cpu_640_int8": _row("d1_ort_cpu_640_int8", 50.0, 11.0, [("int8", 0.56)])}
    ds = b.build_deltas(rows)
    p50 = next(d for d in ds if d["metric"] == "p50_ms")
    assert p50["abs"] == -50.0 and p50["pct"] == -50.0
    acc = next(d for d in ds if d["metric"].startswith("accuracy"))
    assert acc["abs"] == pytest.approx(-0.02)
    res = {"configs": list(rows.values()), "deltas": ds,
           "_meta": {"utc": "T", "hardware": {"gpu": "g", "cpu": "c"}, "versions": {"torch": "t", "onnxruntime": "o"}, "warmup": 50, "n": 300}}
    for c in res["configs"]:
        c["provider_used"] = "CPUExecutionProvider"
        c["memory"].update(torch_max_allocated_mb=None, vram_pid_peak_mb=None)
    md = b.render_markdown(res)
    assert "d1_ort_cpu_640_int8" in md and "Before → after" in md


def test_same_accuracy_key_gives_no_delta():  # PT fp32 vs fp16 share one (not re-evaluated) number
    rows = {"d1_pt_fp32": _row("d1_pt_fp32", 12.0, 21.0, [("k", 0.63)]), "d1_pt_fp16": _row("d1_pt_fp16", 11.0, 21.0, [("k", 0.63)])}
    assert not [d for d in b.build_deltas(rows) if d["metric"].startswith("accuracy")]


def test_letterbox_shape():
    import cv2
    import numpy as np

    out = b.letterbox(np.zeros((375, 1242, 3), np.uint8), (544, 960), cv2, np)
    assert out.shape == (544, 960, 3)


def _run(det, lane, fus, e2e, dec=0.0):
    sec = {"detect_track": {"p50": det}, "lane": {"p50": lane}, "fusion": {"p50": fus}, "e2e": {"p50": e2e},
           "decode": {"p50": dec}, "fps_from_mean_e2e": 1.0}
    return {"sequential": sec, "parallel": sec}


def test_stage_p50_skips_scalars():
    p = r.stage_p50(_run(1, 2, 3, 6))
    assert p["lane"] == 2 and "fps_from_mean_e2e" not in p


def test_decompose_gap_lane_dominates():
    slow = r.stage_p50(_run(22.3, 120.2, 1.1, 148.1))
    fast = r.stage_p50(_run(9.8, 8.0, 0.4, 18.5))
    g = r.decompose_gap(slow, fast)
    assert g["total_ms"] == pytest.approx(129.6)
    assert r.dominant_stage(g) == "lane"
    assert g["stages"]["lane"]["share_pct"] == pytest.approx(100 * 112.2 / 129.6)
    assert g["residual_ms"] == pytest.approx(129.6 - (12.5 + 112.2 + 0.7))
    assert "lane" in r.explain(g, 13.4, same_runtime=False) and "meta_diff" in r.explain(g, 13.4, False)


def test_meta_diff():
    d = r.meta_diff({"argv": ["a"], "torch": "1"}, {"argv": ["a", "--x"], "torch": "1"})
    assert list(d) == ["argv"]
