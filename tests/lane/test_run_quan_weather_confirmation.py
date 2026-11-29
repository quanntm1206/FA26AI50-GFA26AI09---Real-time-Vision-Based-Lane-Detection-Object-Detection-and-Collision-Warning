"""U2 weather run must bind one pre-registered CARLA episode."""

import pytest

from scripts.run_quan_weather_confirmation import validate_weather_capture


def _protocol():
    return {"carla_weather_confirmation": {
        "map": "Town05_Opt", "road_id": 19, "lane_id": -1,
        "station_m": 15.0, "frames": 30, "seed": 201,
        "weather": "SoftRainSunset", "side": "right", "maneuver": "cross",
        "max_new_image_bytes": 500_000_000, "max_elapsed_seconds": 1200}}


def _capture():
    return {"schema": "quan-carla-roadline-depth-dynamic-v2",
            "status": "CAPTURE_COMPLETE", "map": "Carla/Maps/Town05_Opt",
            "route": {"road_id": 19, "lane_id": -1, "station_m": 15.0},
            "frame_count": 30, "seed": 201, "weather": "SoftRainSunset",
            "episode_id": "right__cross", "image_bytes": 100,
            "elapsed_seconds": 10, "full_semantic_tags_evaluator_only": True,
            "warning_enabled": False}


def test_weather_capture_accepts_exact_lock_and_rejects_mismatch():
    validate_weather_capture(_protocol(), _capture())
    wrong = _capture()
    wrong["weather"] = "ClearNoon"
    with pytest.raises(RuntimeError, match="weather"):
        validate_weather_capture(_protocol(), wrong)
