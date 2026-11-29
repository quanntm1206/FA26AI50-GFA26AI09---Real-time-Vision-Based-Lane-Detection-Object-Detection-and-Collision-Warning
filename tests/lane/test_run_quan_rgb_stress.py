"""U1 photometric transforms are deterministic and preserve geometry."""

import numpy as np
import pytest

from scripts.run_quan_rgb_stress import apply_transform


def test_gamma_dark_and_bright_are_exact_uint8_rules():
    rgb = np.array([[[0, 64, 255]]], dtype=np.uint8)
    dark = apply_transform(rgb, "gamma_power_1p4_dark")
    bright = apply_transform(rgb, "gamma_power_0p7_bright")
    expected_dark = np.rint(255 * (rgb.astype(float) / 255) ** 1.4).astype(np.uint8)
    expected_bright = np.rint(255 * (rgb.astype(float) / 255) ** .7).astype(np.uint8)
    np.testing.assert_array_equal(dark, expected_dark)
    np.testing.assert_array_equal(bright, expected_bright)
    assert dark.shape == bright.shape == rgb.shape


def test_saturation_half_preserves_gray_and_rejects_unknown_transform():
    rgb = np.array([[[120, 120, 120], [255, 0, 0]]], dtype=np.uint8)
    result = apply_transform(rgb, "sat_half")
    np.testing.assert_array_equal(result[0, 0], rgb[0, 0])
    assert result.shape == rgb.shape
    with pytest.raises(ValueError, match="condition"):
        apply_transform(rgb, "unexpected")
