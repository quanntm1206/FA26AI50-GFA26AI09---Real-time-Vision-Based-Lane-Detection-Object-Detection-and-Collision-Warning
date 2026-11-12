"""Real engine on 3 KITTI frames. Needs MODELS_DIR (weights) and DATA_DIR (KITTI Tracking); skipped otherwise.
Run with `pytest -m models`."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.models

MODELS = os.environ.get("MODELS_DIR")
DATA = os.environ.get("DATA_DIR")
REQUIRED = ["object/yolov8s_best.pt", "marking_c16_ensemble.onnx", "lane_onnx/clrnet-r18.onnx"]
SEQ = "KITTI/Tracking/training/image_02/0000"

have_models = bool(MODELS) and all((Path(MODELS) / f).is_file() for f in REQUIRED)
have_data = bool(DATA) and (Path(DATA) / SEQ / "000002.png").is_file()


@pytest.fixture(scope="module")
def engine():
    from engine import Engine

    e = Engine()
    yield e
    e.close()


@pytest.mark.skipif(not (have_models and have_data), reason="MODELS_DIR / DATA_DIR not available")
def test_three_kitti_frames_and_session_isolation(engine):
    import cv2

    frames = [cv2.imread(str(Path(DATA) / SEQ / f"{i:06d}.png")) for i in range(3)]
    info = engine.info()
    assert info["models_loaded"] and info["vendor"]["ok"] and info["fusion_gp_enabled"]

    def run():
        s = engine.new_session()
        try:
            return [s.process(f) for f in frames]
        finally:
            s.close()

    a, b = run(), run()
    for r in a:
        assert r["width"] == 1242 and r["height"] == 375 and r["fuc_status"] == "warmup"
        assert set(r["ms"]) == {"detect_track", "lane", "fusion", "e2e"}
        assert r["lane"] is not None
        for o in r["objects"]:
            assert o["z_m"] > 0 and o["level"] in (0, 1, 2) and "in_path" in o
    assert any(r["objects"] for r in a), "no detections on KITTI 0000 frames 0-2"
    # a second session starts from clean tracker / TTC / FUc state: identical output, ids may differ (global counter)
    for ra, rb in zip(a, b, strict=True):
        assert len(ra["objects"]) == len(rb["objects"])
        assert [round(o["z_m"], 3) for o in ra["objects"]] == [round(o["z_m"], 3) for o in rb["objects"]]
    ids = [{o["track_id"] for o in r["objects"]} for r in a]
    assert ids[0] & ids[1], "tracker did not keep ids across frames of one session"
