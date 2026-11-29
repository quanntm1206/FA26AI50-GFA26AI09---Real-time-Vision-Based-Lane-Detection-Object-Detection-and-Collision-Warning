import json
import os
from pathlib import Path

import pytest
from PIL import Image

from scripts.render_quan_lane_alpha import build_alpha, parse_lanes, render_frame, validate_sources


def test_prediction_parser_uses_original_image_bounds(tmp_path: Path) -> None:
    prediction = tmp_path / "frame.lines.txt"
    prediction.write_text("1 2 20 30\n", encoding="utf-8")
    assert parse_lanes(prediction, 40, 50) == [[(1.0, 2.0), (20.0, 30.0)]]
    prediction.write_text("1 2 40 30\n", encoding="utf-8")
    with pytest.raises(ValueError, match="original-image"):
        parse_lanes(prediction, 40, 50)
    prediction.write_text("1 2 3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="odd lane coordinate"):
        parse_lanes(prediction, 40, 50)


def test_hud_render_does_not_require_or_show_numeric_metric() -> None:
    image = Image.new("RGB", (40, 30), "black")
    record = {
        "frame_id": "f1", "lane_position": {"state": "UNKNOWN", "reason_codes": ["CALIBRATION_UNAVAILABLE"],
        "center_offset_m": 99.0}, "lane_alert": {"correction_cm_rounded": 9999, "audio_allowed": True},
    }
    rendered = render_frame(image, [[(1.0, 1.0), (20.0, 20.0)]], record, "software_fixture")
    assert rendered.size == (40, 126)
    assert image.size == (40, 30)


def test_existing_run_is_rejected_before_source_read(tmp_path: Path) -> None:
    output = tmp_path / "frozen_run"
    output.mkdir()
    with pytest.raises(FileExistsError, match="new run_id"):
        build_alpha(tmp_path / "missing.json", tmp_path / "records.jsonl",
                    tmp_path / "report.json", tmp_path / "deployment.json", output)


@pytest.mark.skipif(not os.environ.get("ADAS_QUAN_ARTIFACT_ROOT"), reason="requires frozen external Lane artifacts")
def test_frozen_onnx_replay_provenance_validates() -> None:
    root = Path(os.environ["ADAS_QUAN_ARTIFACT_ROOT"]) / "lane"
    replay = root / "step_c" / "20260928" / "recorded_replay_clrnet_val"
    fixture_path = replay / "fixture.json"
    records_path = replay / "replay_records.jsonl"
    report_path = replay / "replay_report.json"
    deployment_path = root / "step_b" / "20260928" / "deployment_manifest.json"
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    records = [json.loads(line) for line in records_path.read_text(encoding="utf-8").splitlines()]
    report = json.loads(report_path.read_text(encoding="utf-8"))
    source = validate_sources(fixture, records, report, fixture_path, report_path, deployment_path)
    assert len(records) == 30
    assert source["model_id"] == "clrnet-r18"
    assert source["config_sha256"]
