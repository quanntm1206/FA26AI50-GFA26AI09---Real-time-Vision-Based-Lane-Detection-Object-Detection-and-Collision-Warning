import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "loadtest"))
import summarize as sm  # noqa: E402

FIX = Path(__file__).parent / "fixtures" / "loadtest_tiny"


def test_read_stats_and_status_breakdown():
    rows = sm.read_stats(FIX / "u10_stats.csv")
    f = rows["/api/frame"]
    assert f["requests"] == 200 and f["failures"] == 30 and abs(f["fail_pct"] - 15.0) < 1e-9
    assert f["p95"] == 2500 and f["p99"] == 3000 and f["avg"] == 1400.0 and f["rps"] == 8.0
    assert sm.read_status_breakdown(FIX / "u10_failures.csv") == {"503": 25, "500": 5}
    assert sm.read_status_breakdown(FIX / "missing.csv") == {}


def test_first_breach_picks_lowest_step():
    s = sm.summarize(FIX, with_hardware=False)
    assert [x["users"] for x in s["steps"]] == [1, 10]
    assert s["first_threshold_breach"]["users"] == 10
    assert any("p95" in r for r in s["first_threshold_breach"]["reasons"])
    assert sm.first_breach(s["steps"][:1]) is None


def test_failure_threshold_alone_triggers():
    step = {"users": 5, "frame": {"p95": 10.0, "fail_pct": sm.FAIL_LIMIT_PCT + 0.5}}
    assert sm.first_breach([step])["users"] == 5


def test_peaks_ignore_idle_samples():
    samples = [json.loads(x) for x in (FIX / "samples.jsonl").read_text().splitlines()]
    p = sm.peaks_per_step(samples)
    assert set(p) == {"u1", "u10"}
    assert p["u1"]["gpu_util_pct"] == 45 and p["u1"]["gpu_mem_mib"] == 4100
    assert abs(p["u1"]["inference_mem_mib"] - 2.2 * 1024) < 1e-6
    assert p["u1"]["inference_cpu_pct"] == 80.0 and p["u10"]["inference_cpu_pct"] == 150.0


def test_markdown_table():
    md = sm.to_markdown(sm.summarize(FIX, with_hardware=False))
    assert "| 10 | /api/frame | 200 | 8.00 | 1400 | 1500 | 2500 | 3000 | 15.00 |" in md
    assert "first reached at 10 users" in md
    assert "500: 5, 503: 25" in md
