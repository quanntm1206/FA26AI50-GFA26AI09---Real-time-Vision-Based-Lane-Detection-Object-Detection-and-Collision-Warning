import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "phone"))
import app_fps_report as rep  # noqa: E402


def _var(fps, warn, n_runs=3, report_only=False, runs=()):
    return {"n_runs": n_runs, "report_only": report_only, "fps_0_5min_mean": fps, "warn_rate_5_20min_mean": warn,
            "runs": [{"dir": d, "warn_rate_5_20min": w} for d, w in runs]}


def _data():
    return {
        "version": "app_fps_v1",
        "variants": {
            "F9": _var(9.0, 8.0),
            "F11": _var(10.0, 10.5),
            "F12": _var(14.0, 12.0),
            "F13": _var(14.5, 12.5),
            "F11U": _var(17.0, 15.0, n_runs=1, report_only=True),
            "F20": _var(20.0, 20.0, n_runs=2),  # fewer than 3 valid runs: not judged
            "F12S": _var(13.0, 9.0, runs=[("mainF12S_r1", 8.0), ("mainF12S_r2", 8.5), ("mainF12S_r3", 10.5)]),
        },
        "amendment_3": {
            "variants": {"F12S": {"thermal_samples": {
                "mainF12S_r1": {"NONE": 100, "MODERATE": 300},
                "mainF12S_r2": {"NONE": 200, "LIGHT": 50, "MODERATE": 250},
                "mainF12S_r3": {"NONE": 400},
            }}},
            "decision": {"passing": ["F12L", "F13"], "winner_by_rule": "F13", "default_change_in_this_commit": False},
        },
    }


def test_t10_t15_only_variants_with_three_runs():
    t = rep.conclusion(_data())["targets"]
    assert t["T10"]["variants_checked"] == ["F9", "F11", "F12", "F13", "F12S"]
    assert t["T10"]["pass"] == ["F11", "F12", "F13"]
    assert t["T15"]["pass"] == []
    assert t["T15"]["failed_for_all"] is True
    assert t["T15"]["best"] == {"variant": "F13", "fps_0_5min_mean": 14.5}


def test_t15_not_failed_for_all_when_a_variant_reaches_it():
    d = _data()
    d["variants"]["F13"]["fps_0_5min_mean"] = 15.0
    t = rep.conclusion(d)["targets"]["T15"]
    assert t["pass"] == ["F13"]
    assert t["failed_for_all"] is False


def test_thermal_cap_f11u_vs_capped():
    cap = rep.conclusion(_data())["thermal_cap"]
    assert cap["uncapped"] == "F11U" and cap["n_runs"] == 1 and cap["report_only"] is True
    assert cap["higher_than_all"] is True and cap["reaches_T15"] is True
    assert list(cap["vs"]) == ["F11", "F12", "F13"]
    assert cap["vs"]["F11"] == {"fps_0_5min_mean": 10.0, "warn_rate_5_20min_mean": 10.5,
                                "fps_delta": 7.0, "warn_rate_delta": 4.5}
    assert cap["vs"]["F13"]["fps_delta"] == 2.5 and cap["vs"]["F13"]["warn_rate_delta"] == 2.5


def test_thermal_cap_not_higher_and_missing():
    d = _data()
    d["variants"]["F11U"]["warn_rate_5_20min_mean"] = 11.0   # below F13 (12.5)
    assert rep.conclusion(d)["thermal_cap"]["higher_than_all"] is False
    del d["variants"]["F11U"]
    c = rep.conclusion(d)
    assert c["thermal_cap"] is None
    assert "No F11U run" in rep.conclusion_md(c)


def test_default_change_is_amendment_3_winner_and_separate_commit():
    dc = rep.conclusion(_data())["default_change"]
    assert dc["winner_by_rule"] == "F13" and dc["passing"] == ["F12L", "F13"]
    assert dc["winner_warn_rate_5_20min_mean"] == 12.5
    assert dc["note"] == "see git log: app default = F13"


def test_f12s_thermal_share_and_warn_rate_per_run():
    f = rep.conclusion(_data())["f12s_thermal"]
    assert f["available"] is True and f["warn_rate_5_20min_mean"] == 9.0
    shares = {r["run"]: (r["moderate_samples"], r["total_samples"], r["moderate_share"], r["warn_rate_5_20min"])
              for r in f["runs"]}
    assert shares == {"mainF12S_r1": (300, 400, 0.75, 8.0), "mainF12S_r2": (250, 500, 0.5, 8.5),
                      "mainF12S_r3": (0, 400, 0.0, 10.5)}


def test_without_amendment_3_falls_back_to_notes():
    d = _data()
    del d["amendment_3"]
    c = rep.conclusion(d)
    assert c["default_change"]["winner_by_rule"] is None
    assert c["f12s_thermal"]["available"] is False
    md = rep.conclusion_md(c)
    assert "amendment 3 notes" in md and "the default does not change" in md
    assert "see git log" not in md


def test_not_run_f14_and_purity():
    d = _data()
    before = copy.deepcopy(d)
    c = rep.conclusion(d)
    assert d == before
    assert c["not_run"] == {"F14": "thermal app_v10, future work"}
    assert json.loads(json.dumps(c)) == c


def test_md_section_content():
    md = rep.conclusion_md(rep.conclusion(_data()))
    assert md.startswith("## Conclusion\n") and md.endswith(".\n") and not md.endswith("\n\n")
    assert "PASS **F11, F12, F13**" in md
    assert "**failed for all** 5 variants" in md
    assert "| F11 | 10.00 | 10.50 | +7.00 | +4.50 |" in md
    assert "This fits a thermal cap limiting FPS." in md
    assert "see git log: app default = F13." in md
    assert "| mainF12S_r1 | 300 / 400 | 75.0 % | 8.00 |" in md
    assert "| mainF12S_r3 | 0 / 400 | 0.0 % | 10.50 |" in md
    assert "**Not run:** F14 (thermal app_v10, future work)." in md


def test_put_md_section_append_replace_idempotent():
    sec1 = "## Conclusion\n\nfirst\n"
    sec2 = "## Conclusion\n\nsecond\n"
    base = "# Title\n\n## Results\n\ntext\n"
    once = rep.put_md_section(base, sec1)
    assert once == base + "\n" + sec1
    assert rep.put_md_section(once, sec1) == once
    assert rep.put_md_section(once, sec2) == base + "\n" + sec2
    # a Conclusion section in the middle keeps the sections after it
    mid = "# T\n\n## A\n\na\n\n## Conclusion\n\nold\n\n### sub\n\nold sub\n\n## B\n\nb\n"
    out = rep.put_md_section(mid, sec2)
    assert out == "# T\n\n## A\n\na\n\n" + sec2 + "\n## B\n\nb\n"
    assert out.count("## Conclusion") == 1 and "old" not in out
    assert rep.put_md_section(out, sec2) == out


def _files(tmp_path, md_text="# Report\n\n## Results\n\ntext\n"):
    jp, mp = tmp_path / "app_fps_v1.json", tmp_path / "app_fps_v1.md"
    jp.write_bytes(json.dumps(_data(), indent=1).encode("utf-8"))
    mp.write_bytes(md_text.encode("utf-8"))
    return jp, mp


def test_conclusion_only_rewrites_json_and_md_idempotently(tmp_path):
    jp, mp = _files(tmp_path)
    rep.main(["--conclusion-only", "--json", str(jp)])
    first = (jp.read_bytes(), mp.read_bytes())
    data = json.loads(jp.read_text(encoding="utf-8"))
    assert {k: v for k, v in data.items() if k != "conclusion"} == _data()
    assert data["conclusion"] == rep.conclusion(_data())
    md = mp.read_text(encoding="utf-8")
    assert md.startswith("# Report\n\n## Results\n\ntext\n\n## Conclusion\n") and md.count("## Conclusion") == 1
    rep.main(["--conclusion-only", "--json", str(jp)])
    assert (jp.read_bytes(), mp.read_bytes()) == first


def test_conclusion_only_replaces_stale_json_block_and_md_section(tmp_path):
    jp, mp = _files(tmp_path, "# Report\n\n## Conclusion\n\nstale\n\n## Next\n\nn\n")
    d = _data()
    d["conclusion"] = {"stale": True}
    jp.write_bytes(json.dumps(d, indent=1).encode("utf-8"))
    rep.main(["--conclusion-only", "--json", str(jp), "--md", str(mp)])
    data = json.loads(jp.read_text(encoding="utf-8"))
    assert data["conclusion"] == rep.conclusion(_data())
    md = mp.read_text(encoding="utf-8")
    assert "stale" not in md and md.count("## Conclusion") == 1 and md.endswith("## Next\n\nn\n")


def test_conclusion_only_keeps_crlf(tmp_path):
    jp, mp = _files(tmp_path)
    mp.write_bytes(b"# Report\r\n\r\n## Results\r\n\r\ntext\r\n")
    rep.main(["--conclusion-only", "--json", str(jp)])
    raw = mp.read_bytes()
    assert b"\r\n" in raw and b"\n" not in raw.replace(b"\r\n", b"")


def test_cli_requires_json_or_run_data(tmp_path):
    with pytest.raises(SystemExit):
        rep.main(["--conclusion-only"])
    with pytest.raises(SystemExit):
        rep.main(["--out", str(tmp_path / "x.json")])
