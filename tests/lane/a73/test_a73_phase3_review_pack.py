import importlib.util
import sys
from pathlib import Path

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts/lane"))
SPEC = importlib.util.spec_from_file_location(
    "a73_phase3_review_pack", Path(__file__).resolve().parents[3] / "scripts/lane/a73_phase3_review_pack.py"
)
pack = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pack)


def test_job_segments_partition_exactly(tmp_path):
    xml = tmp_path / "export.xml"
    xml.write_text("""<annotations><meta><task><segments>
      <segment><id>2</id><start>0</start><stop>1</stop></segment>
      <segment><id>3</id><start>2</start><stop>2</stop></segment>
    </segments></task></meta></annotations>""", encoding="utf-8")
    segments = pack._segments(xml, 3)
    assert [pack._job(i, segments) for i in range(3)] == [2, 2, 3]
    with pytest.raises(ValueError, match="partition"):
        pack._segments(xml, 4)


def test_review_template_cannot_pass_as_human_attestation():
    manifest = pack.review_template(2, 597)
    assert manifest["status"] == "draft"
    assert manifest["reviewed_frames"] == 0
    assert manifest["annotation_sha256"] == ""


def test_context_clip_window_is_centered_and_bounded():
    event = {"observations": [{"t_ms": 516000}, {"t_ms": 518000}, {"t_ms": 520000}]}
    assert pack._context_window(event, 1200) == (513.0, 10.0)
    event = {"observations": [{"t_ms": 1000}, {"t_ms": 3000}]}
    assert pack._context_window(event, 20) == (0.0, 10.0)
