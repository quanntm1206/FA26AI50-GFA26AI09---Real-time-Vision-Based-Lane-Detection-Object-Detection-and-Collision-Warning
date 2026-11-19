"""Full CARLA semantic tags are evaluator-only sidecars."""

import numpy as np
import pytest

from scripts.capture_quan_carla_roadline_dynamic import (decode_semantic_tags,
                                                         validate_route,
                                                         validate_weather)


def test_decode_full_tags_from_raw_red_channel():
    raw = bytes([1, 2, 24, 255, 9, 8, 3, 255])
    tags = decode_semantic_tags(raw, 2, 1)
    np.testing.assert_array_equal(tags, np.array([[24, 3]], dtype=np.uint8))


def test_decode_rejects_wrong_shape():
    with pytest.raises(ValueError, match="byte count"):
        decode_semantic_tags(b"\0", 2, 1)


def test_unseen_route_config_is_explicit_and_safe():
    assert validate_route("Town05_Opt", 19, 15.0) == ("Town05_Opt", 19, 15.0)
    with pytest.raises(ValueError, match="route"):
        validate_route("Town10HD_Opt", 19, 15.0)


def test_weather_is_preselected_not_arbitrary():
    assert validate_weather("SoftRainSunset") == "SoftRainSunset"
    with pytest.raises(ValueError, match="weather"):
        validate_weather("RandomWeather")
