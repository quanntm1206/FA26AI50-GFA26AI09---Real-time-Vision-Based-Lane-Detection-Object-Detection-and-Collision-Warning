import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "phone"))
import summarize_level3_bench as sb  # noqa: E402


def _doc(tag, lat, plugged=0, seen=False):
    runs = [{"run": i, "n": len(lat), "p50_ms": 1.0, "p95_ms": 2.0, "mean_ms": 1.5, "hz": 666.0,
             "battery_start": {"pct": 80, "plugged": 0, "temp_c": 30.0}, "battery_end": {"pct": 79, "plugged": plugged, "temp_c": 31.0},
             "battery_drop_pct": 1, "max_battery_temp_c": 31.0, "max_thermal_status": 0, "plugged_seen": seen, "latency_ms": lat}
            for i in (1, 2, 3)]
    return {"variant": tag.rsplit("_p", 1)[0], "ok": True, "ep": "cpu", "runs": runs}


def test_pooled_percentiles():
    runs = [{"latency_ms": [float(i) for i in range(1, 101)]}]
    p = sb.pooled(runs)
    assert p["n"] == 100 and abs(p["mean_ms"] - 50.5) < 1e-9 and abs(p["hz"] - 1000 / 50.5) < 1e-9
    assert 49 < p["p50_ms"] < 52 and 94 < p["p95_ms"] < 97


def test_summarize_battery_flag(tmp_path):
    raw = tmp_path
    (raw / "op_fp32_cpu_p1.json").write_text(json.dumps(_doc("op_fp32_cpu_p1", [10.0, 12.0, 11.0])))
    (raw / "op_fp32_cpu_p1.samples.json").write_text(json.dumps([{"powered": [], "skin": 31.0}, {"powered": [], "skin": 33.5}]))
    (raw / "app_det_p1.json").write_text(json.dumps(_doc("app_det_p1", [5.0, 6.0], plugged=2)))
    res = sb.summarize(raw)
    v = res["variants"]["op_fp32_cpu"]
    assert v["ok"] and v["timed_runs"] == 3 and v["max_skin_temp_c"] == 33.5 and v["on_battery_every_timed_run"]
    assert v["battery_drop_pct_total"] == 3
    assert not res["variants"]["app_det"]["on_battery_every_timed_run"]
    assert res["on_battery_every_timed_run"] is False
    assert any(k.endswith("_lat_op_fp32_cpu") for k in res["latency"])


def test_dumpsys_powered_flag_breaks_battery_only(tmp_path):
    (tmp_path / "app_det_p1.json").write_text(json.dumps(_doc("app_det_p1", [5.0])))
    (tmp_path / "app_det_p1.samples.json").write_text(json.dumps([{"powered": ["USB"], "skin": 30.0}]))
    assert not sb.summarize(tmp_path)["variants"]["app_det"]["on_battery_every_timed_run"]
