from contextlib import nullcontext
import math
import os
import time
import unittest
from unittest.mock import patch

import adas_baselines.depth.looming as looming_module
from adas_baselines.depth.looming import (
    LoomingConfig,
    LoomingDetector,
    LoomingFusionDecision,
    LoomingObservation,
    LoomingScoreDiagnostics,
    fuse_looming_warning,
)
from adas_baselines.depth.ttc import TTC_METHODS


WIDTH = 200
HEIGHT = 150


def blank(value: float = 0.0, *, width: int = WIDTH, height: int = HEIGHT) -> list[list[float]]:
    return [[value for _ in range(width)] for _ in range(height)]


def rectangle(
    *,
    center_x: int = 100,
    center_y: int = 75,
    width: int,
    height: int,
    value: float = 255.0,
    background: float = 0.0,
    frame_width: int = WIDTH,
    frame_height: int = HEIGHT,
) -> list[list[float]]:
    frame = blank(background, width=frame_width, height=frame_height)
    left = center_x - width // 2
    top = center_y - height // 2
    for y in range(top, top + height):
        for x in range(left, left + width):
            if 0 <= x < frame_width and 0 <= y < frame_height:
                frame[y][x] = value
    return frame


def textured_rectangle(
    *, center_x: int, center_y: int, width: int, height: int
) -> list[list[float]]:
    frame = blank(20.0)
    left = center_x - width // 2
    top = center_y - height // 2
    for y in range(top, top + height):
        for x in range(left, left + width):
            if 0 <= x < WIDTH and 0 <= y < HEIGHT:
                frame[y][x] = 220.0 if ((x // 3) + (y // 3)) % 2 else 70.0
    return frame


def circle(*, center_x: int = 100, center_y: int = 75, radius: int) -> list[list[float]]:
    frame = blank()
    radius_squared = radius * radius
    for y in range(max(0, center_y - radius), min(HEIGHT, center_y + radius + 1)):
        for x in range(max(0, center_x - radius), min(WIDTH, center_x + radius + 1)):
            if (x - center_x) ** 2 + (y - center_y) ** 2 <= radius_squared:
                frame[y][x] = 255.0
    return frame


def two_expanding_objects(fast_size: int, slow_size: int) -> list[list[float]]:
    frame = blank()
    for center_x, center_y, size, value in (
        (58, 72, fast_size, 255.0),
        (145, 82, slow_size, 210.0),
    ):
        left = center_x - size // 2
        top = center_y - size // 2
        for y in range(top, top + size):
            for x in range(left, left + size):
                if 0 <= x < WIDTH and 0 <= y < HEIGHT:
                    frame[y][x] = value
    return frame


def two_rectangles(left_size: int, right_x: int) -> list[list[float]]:
    frame = blank()
    for y in range(60 - left_size // 2, 60 + left_size // 2):
        for x in range(55 - left_size // 2, 55 + left_size // 2):
            frame[y][x] = 255.0
    for y in range(80, 104):
        for x in range(right_x - 12, right_x + 12):
            frame[y][x] = 210.0
    return frame


def rotate_about_center(frame: list[list[float]], angle_degrees: float) -> list[list[float]]:
    result = blank()
    angle = math.radians(angle_degrees)
    cosine, sine = math.cos(angle), math.sin(angle)
    center_x, center_y = (WIDTH - 1) / 2.0, (HEIGHT - 1) / 2.0
    for y in range(HEIGHT):
        for x in range(WIDTH):
            dx, dy = x - center_x, y - center_y
            source_x = round(center_x + cosine * dx + sine * dy)
            source_y = round(center_y - sine * dx + cosine * dy)
            if 0 <= source_x < WIDTH and 0 <= source_y < HEIGHT:
                result[y][x] = frame[source_y][source_x]
    return result


def road_texture() -> list[list[float]]:
    frame = blank(35.0)
    for y in range(HEIGHT):
        horizon_weight = max(0.0, (y - 35) / (HEIGHT - 35))
        for x in range(WIDTH):
            lane_edge = abs(x - WIDTH / 2.0) / max(0.1, horizon_weight)
            texture = ((x * 17 + y * 31 + (x * y) % 23) % 37) * 2.0
            if y > 35 and 34.0 < lane_edge < 39.0:
                frame[y][x] = 230.0
            elif y > 35:
                frame[y][x] = 45.0 + texture
            else:
                frame[y][x] = 90.0 + texture * 0.5
    return frame


def translate_frame(
    frame: list[list[float]], offset_x: int, offset_y: int
) -> list[list[float]]:
    result = blank(35.0)
    for y in range(HEIGHT):
        source_y = y - offset_y
        if not 0 <= source_y < HEIGHT:
            continue
        for x in range(WIDTH):
            source_x = x - offset_x
            if 0 <= source_x < WIDTH:
                result[y][x] = frame[source_y][source_x]
    return result


def translate_frame_wrapped(
    frame: list[list[float]], offset_x: int, offset_y: int
) -> list[list[float]]:
    return [
        [frame[(y - offset_y) % HEIGHT][(x - offset_x) % WIDTH] for x in range(WIDTH)]
        for y in range(HEIGHT)
    ]


def scene_with_objects(
    background: list[list[float]],
    objects: list[tuple[int, int, int, int]],
) -> list[list[float]]:
    frame = [row[:] for row in background]
    for center_x, center_y, width, height in objects:
        left = center_x - width // 2
        top = center_y - height // 2
        for y in range(top, top + height):
            for x in range(left, left + width):
                if 0 <= x < WIDTH and 0 <= y < HEIGHT:
                    frame[y][x] = 220.0 if ((x // 3) + (y // 3)) % 2 else 70.0
    return frame


def textured_background_for(
    frame: list[list[float]],
    background: list[list[float]],
    *,
    blank_value: float = 0.0,
) -> list[list[float]]:
    return [
        [pixel if pixel != blank_value else background[y][x] for x, pixel in enumerate(row)]
        for y, row in enumerate(frame)
    ]


def antialiased_square(
    size: float,
    *,
    center_x: int = 100,
    center_y: int = 75,
) -> tuple[list[list[float]], tuple[float, float, float, float]]:
    half = max(2.0, size / 2.0)
    frame = blank(15.0)
    for y in range(HEIGHT):
        for x in range(WIDTH):
            distance = max(abs(x - center_x), abs(y - center_y))
            coverage = min(1.0, max(0.0, half + 0.5 - distance))
            frame[y][x] = round(15.0 * (1.0 - coverage) + 230.0 * coverage)
    return frame, (
        float(max(0, math.floor(center_x - half - 1.0))),
        float(max(0, math.floor(center_y - half - 1.0))),
        float(min(WIDTH, math.ceil(center_x + half + 1.0))),
        float(min(HEIGHT, math.ceil(center_y + half + 1.0))),
    )


class LoomingTests(unittest.TestCase):
    def detector(self, **overrides: object) -> LoomingDetector:
        values: dict[str, object] = {
            "motion_search_radius": 5,
            "high_score_threshold": 0.18,
            "minimum_confidence": 0.08,
            "accumulator_decay_per_second": 0.8,
            "refractory_seconds": 1.0,
            "max_frame_gap_seconds": 0.6,
        }
        values.update(overrides)
        return LoomingDetector(LoomingConfig(**values))

    @staticmethod
    def score_track(
        detector: LoomingDetector,
        bounds: tuple[float, float, float, float],
        track_id: str = "car",
        *,
        in_ego_path: bool | None = True,
        fresh: bool | None = True,
        association_stable: bool | None = True,
        normalized: bool = False,
    ) -> LoomingObservation:
        return detector.score_region(
            bounds,
            track_id=track_id,
            in_ego_path=in_ego_path,
            fresh=fresh,
            association_stable=association_stable,
            normalized=normalized,
        )

    def test_contracts_are_frozen_and_runtime_validated(self) -> None:
        observation = LoomingObservation(0.0, None, 0.2, 0.3, 0.1, None, "ok")
        decision = LoomingFusionDecision("safe", "safe", False, "agree", ("baseline_safe",))
        with self.assertRaises(AttributeError):
            observation.looming_score = 0.5  # type: ignore[misc]
        with self.assertRaises(AttributeError):
            decision.fused_warning = "warning"  # type: ignore[misc]
        with self.assertRaisesRegex(ValueError, "looming_score"):
            LoomingObservation(0.0, None, 1.1, 0.3, None, None, "invalid")
        with self.assertRaisesRegex(TypeError, "in_ego_path"):
            LoomingObservation(0.0, None, 0.1, 0.3, None, 1, "invalid")  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "reason"):
            LoomingObservation(0.0, None, 0.1, 0.3, None, True, 7)  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "width"):
            LoomingConfig(width=True)  # type: ignore[arg-type]

    def test_default_persistence_is_exactly_rolling_three_of_five(self) -> None:
        config = LoomingConfig()
        self.assertEqual(config.persistence_window, 5)
        self.assertEqual(config.persistence_required, 3)

    def test_confidence_model_is_versioned_and_validated(self) -> None:
        self.assertEqual(LoomingConfig().confidence_model, "legacy_v1")
        self.assertEqual(
            LoomingConfig(confidence_model="residual_directional_v2").confidence_model,
            "residual_directional_v2",
        )
        with self.assertRaisesRegex(TypeError, "confidence_model"):
            LoomingConfig(confidence_model=2)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "legacy_v1"):
            LoomingConfig(confidence_model="future_v3")

    def test_confidence_model_extension_preserves_v1_positional_config_binding(self) -> None:
        legacy_values = (
            160,
            120,
            3,
            0.07,
            2e-5,
            0.01,
            0.003,
            0.12,
            0.5,
            0.8,
            0.35,
            0.2,
            5,
            3,
            0.6,
            0.9,
            1.2,
            0.7,
            0.5,
            0.2,
            0.9,
            False,
            False,
            False,
            False,
            True,
        )

        config = LoomingConfig(*legacy_values)

        expected_names = (
            "width",
            "height",
            "motion_search_radius",
            "temporal_time_constant_seconds",
            "minimum_delta_seconds",
            "temporal_threshold",
            "emd_response_threshold",
            "receptive_field_radius_normalized",
            "surround_margin_ratio",
            "surround_subtraction_gain",
            "high_score_threshold",
            "minimum_confidence",
            "persistence_window",
            "persistence_required",
            "accumulator_decay_per_second",
            "accumulator_gain",
            "refractory_seconds",
            "max_frame_gap_seconds",
            "global_roi_width_fraction",
            "global_roi_top_fraction",
            "global_roi_bottom_fraction",
            "use_multiplicative_integration",
            "use_population_voting",
            "use_gf_accumulation",
            "use_local_surround_normalization",
            "use_optical_flow_divergence",
        )
        self.assertEqual(
            tuple(getattr(config, name) for name in expected_names),
            legacy_values,
        )
        self.assertEqual(config.confidence_model, "legacy_v1")

    def test_legacy_v1_confidence_numerical_regression(self) -> None:
        detector = self.detector(confidence_model="legacy_v1")
        result: LoomingObservation | None = None
        for index, size in enumerate((18, 23, 29, 36, 44, 53, 63)):
            detector.update(rectangle(width=size, height=size), index * 0.1)
            result = self.score_track(detector, (60, 35, 140, 115))

        assert result is not None
        self.assertAlmostEqual(result.looming_score, 1.0, places=12)
        self.assertAlmostEqual(result.confidence, 0.4033260628581047, places=6)
        self.assertAlmostEqual(result.angular_expansion_rate or 0.0, 6.379560590261776, places=6)
        self.assertEqual(result.reason, "looming_refractory")

    def test_v2_confidence_is_positive_for_expanding_square_and_circle(self) -> None:
        cases = (
            (
                [
                    textured_background_for(
                        rectangle(width=size, height=size), road_texture()
                    )
                    for size in (12, 16, 21, 27, 34, 42, 51)
                ],
                (80, 55, 120, 95),
            ),
            (
                [
                    textured_background_for(circle(radius=radius), road_texture())
                    for radius in (6, 8, 11, 14, 17, 21, 25)
                ],
                (80, 55, 120, 95),
            ),
        )
        for case_index, (frames, bounds) in enumerate(cases):
            with self.subTest(case_index=case_index):
                detector = self.detector(
                    confidence_model="residual_directional_v2",
                    high_score_threshold=0.08,
                    minimum_confidence=0.15,
                )
                positive_confidences: list[float] = []
                result: LoomingObservation | None = None
                for index, frame in enumerate(frames):
                    detector.update(frame, index * 0.1)
                    result = self.score_track(detector, bounds)
                    if (result.angular_expansion_rate or 0.0) > 0.0:
                        positive_confidences.append(result.confidence)

                assert result is not None
                self.assertTrue(positive_confidences)
                self.assertTrue(all(value > 0.0 for value in positive_confidences))
                self.assertIn(result.reason, {"looming_persistent", "looming_refractory"})

        legacy = self.detector(confidence_model="legacy_v1")
        for index, size in enumerate((12, 16, 21, 27, 34, 42, 51)):
            legacy.update(rectangle(width=size, height=size), index * 0.1)
            legacy_result = self.score_track(legacy, (80, 55, 120, 95))
        self.assertEqual(legacy_result.confidence, 0.0)

    def test_v2_normalizes_slow_physical_expansion_into_locked_score_domain(self) -> None:
        detector = self.detector(
            confidence_model="residual_directional_v2",
            motion_search_radius=4,
            receptive_field_radius_normalized=0.04,
            high_score_threshold=0.08,
            minimum_confidence=0.15,
            accumulator_decay_per_second=1.0 / 0.15,
        )
        observations: list[LoomingObservation] = []

        for frame_index in range(24):
            elapsed = frame_index / 15.0
            distance_m = 24.0 - 6.0 * elapsed
            frame, bounds = antialiased_square(160.0 * 1.8 / distance_m)
            frame = textured_background_for(
                frame, road_texture(), blank_value=15.0
            )
            detector.update(frame, elapsed, in_ego_path=True)
            observations.append(
                self.score_track(
                    detector,
                    bounds,
                    track_id="physical-v2",
                )
            )

        self.assertGreaterEqual(max(item.looming_score for item in observations), 0.08)
        cue_frames = [
            index
            for index, observation in enumerate(observations)
            if observation.reason in {"looming_persistent", "looming_refractory"}
        ]
        self.assertTrue(cue_frames)
        self.assertLess(cue_frames[0], 15)
        for frame_index in cue_frames:
            self.assertGreaterEqual(observations[frame_index].looming_score, 0.08)
            self.assertGreaterEqual(observations[frame_index].confidence, 0.15)
        self.assertIn(
            observations[-1].reason,
            {"looming_persistent", "looming_refractory"},
        )
        self.assertEqual(
            fuse_looming_warning("safe", observations[-1]).fused_warning,
            "rapid_approach",
        )

    def test_v2_normalized_drive_formula_is_bounded_and_monotonic(self) -> None:
        residuals = (0.0, 0.0005, 0.002, 0.01, 0.1, 1.0)
        drives = tuple(
            looming_module._normalized_v2_drive(value, 0.002)
            for value in residuals
        )

        self.assertEqual(drives[0], 0.0)
        self.assertEqual(drives[2], 0.5)
        self.assertTrue(all(0.0 <= value <= 1.0 for value in drives))
        self.assertTrue(all(left < right for left, right in zip(drives, drives[1:])))
        for residual, drive in zip(residuals, drives):
            expected = 0.0 if residual == 0.0 else residual / (residual + 0.002)
            self.assertAlmostEqual(drive, expected, places=12)

    def test_v2_controls_and_recession_remain_below_cue_gates(self) -> None:
        control_sequences = (
            [rectangle(width=size, height=size) for size in (63, 53, 44, 36, 29, 23, 18)],
            [
                rectangle(
                    width=36,
                    height=36,
                    value=215.0 if index % 2 else 180.0,
                    background=35.0 if index % 2 else 0.0,
                )
                for index in range(7)
            ],
            [
                rotate_about_center(
                    textured_rectangle(center_x=100, center_y=75, width=54, height=42),
                    angle,
                )
                for angle in (0.0, 1.5, 3.0, 1.5, 0.0, -1.5, 0.0)
            ],
        )
        cue_reasons = {
            "looming_candidate_unsafe",
            "looming_persistent",
            "looming_refractory",
        }
        for case_index, frames in enumerate(control_sequences):
            with self.subTest(case_index=case_index):
                detector = self.detector(
                    confidence_model="residual_directional_v2",
                    high_score_threshold=0.08,
                    minimum_confidence=0.15,
                )
                reasons: list[str] = []
                for index, frame in enumerate(frames):
                    detector.update(frame, index * 0.1)
                    observation = self.score_track(detector, (55, 30, 145, 120))
                    reasons.append(observation.reason)
                    self.assertNotEqual(
                        fuse_looming_warning("safe", observation).fused_warning,
                        "rapid_approach",
                    )
                self.assertTrue(cue_reasons.isdisjoint(reasons))

        detector = self.detector(
            confidence_model="residual_directional_v2",
            high_score_threshold=0.02,
            minimum_confidence=0.01,
        )
        for index, size in enumerate((18, 23, 29, 36, 44, 53, 63, 74)):
            detector.update(rectangle(width=size, height=size), index * 0.1)
            self.score_track(detector, (55, 30, 145, 120), track_id="reversal-v2")
        for index, size in enumerate((63, 53, 44, 36, 29), start=8):
            detector.update(rectangle(width=size, height=size), index * 0.1)
            observation = self.score_track(
                detector, (55, 30, 145, 120), track_id="reversal-v2"
            )
            if (observation.angular_expansion_rate or 0.0) <= 0.0:
                self.assertNotIn(observation.reason, cue_reasons)
                self.assertNotEqual(
                    fuse_looming_warning("safe", observation).fused_warning,
                    "rapid_approach",
                )

    def test_v2_lowest_threshold_lateral_translation_never_emits_cue(self) -> None:
        detector = self.detector(
            confidence_model="residual_directional_v2",
            high_score_threshold=0.08,
            minimum_confidence=0.15,
        )
        cue_reasons = {
            "looming_candidate_unsafe",
            "looming_persistent",
            "looming_refractory",
        }

        for index, center_x in enumerate((65, 69, 73, 77, 81, 85, 89, 93)):
            detector.update(
                textured_rectangle(
                    center_x=center_x,
                    center_y=75,
                    width=38,
                    height=32,
                ),
                index * 0.1,
            )
            observation = self.score_track(
                detector,
                (35, 35, 125, 115),
                track_id="lateral-v2",
            )
            self.assertNotIn(observation.reason, cue_reasons)
            self.assertNotEqual(
                fuse_looming_warning("safe", observation).fused_warning,
                "rapid_approach",
            )

    def test_v2_lowest_threshold_realistic_camera_shake_never_emits_cue(self) -> None:
        detector = self.detector(
            confidence_model="residual_directional_v2",
            high_score_threshold=0.08,
            minimum_confidence=0.15,
        )
        scene = road_texture()
        cue_reasons = {
            "looming_candidate_unsafe",
            "looming_persistent",
            "looming_refractory",
        }

        for index, (offset_x, offset_y) in enumerate(
            ((0, 0), (2, 1), (-1, 2), (1, -2), (-2, -1), (2, 0), (0, 2), (-1, -1))
        ):
            detector.update(
                translate_frame(scene, offset_x, offset_y),
                index * 0.1,
            )
            observation = self.score_track(
                detector,
                (55, 35, 145, 145),
                track_id="shake-v2",
            )
            self.assertNotIn(observation.reason, cue_reasons)
            self.assertNotEqual(
                fuse_looming_warning("safe", observation).fused_warning,
                "rapid_approach",
            )

    def test_score_diagnostics_are_complete_immutable_and_frame_scoped(self) -> None:
        detector = self.detector(confidence_model="residual_directional_v2")
        background = road_texture()
        for index, size in enumerate((12, 16, 21, 27, 34)):
            detector.update(
                textured_background_for(rectangle(width=size, height=size), background),
                index * 0.1,
                in_ego_path=True,
            )
            self.score_track(detector, (80, 55, 120, 95), track_id="diagnostic")

        diagnostics = detector.score_diagnostics("diagnostic")
        self.assertIsInstance(diagnostics, LoomingScoreDiagnostics)
        assert diagnostics is not None
        self.assertEqual(
            set(diagnostics.__dataclass_fields__),
            {
                "interior_expansion",
                "interior_contraction",
                "surround_expansion",
                "surround_contraction",
                "residual_expansion",
                "normalized_drive",
                "population_support",
                "directional_confidence",
                "gf_accumulator",
                "current_positive",
                "score_threshold_passed",
                "confidence_threshold_passed",
                "persistence_threshold_passed",
                "ego_translation_x",
                "ego_translation_y",
                "ego_rotation_rate",
                "ego_motion_inlier_fraction",
                "ego_motion_valid",
                "raw_radial_expansion",
                "compensated_radial_expansion",
                "residual_rotation_score",
                "abstention_reason",
            },
        )
        self.assertGreater(diagnostics.residual_expansion, 0.0)
        self.assertGreater(diagnostics.population_support, 0.0)
        self.assertGreater(diagnostics.directional_confidence, 0.0)
        with self.assertRaises(AttributeError):
            diagnostics.gf_accumulator = 0.0  # type: ignore[misc]
        self.assertIsNotNone(detector.score_diagnostics())
        self.assertIsNone(detector.score_diagnostics("missing"))

        detector.update(rectangle(width=42, height=42), 0.5, in_ego_path=True)
        self.assertIsNone(detector.score_diagnostics("diagnostic"))
        self.assertIsNotNone(detector.score_diagnostics())

    def test_v2_numpy_and_scalar_backends_have_matching_scores_and_diagnostics(self) -> None:
        def run(*, scalar: bool) -> tuple[LoomingObservation, LoomingScoreDiagnostics]:
            context = (
                patch("adas_baselines.depth.looming.np", None)
                if scalar
                else nullcontext()
            )
            with context:
                detector = self.detector(
                    confidence_model="residual_directional_v2",
                    high_score_threshold=0.08,
                    minimum_confidence=0.15,
                )
                result: LoomingObservation | None = None
                for index, size in enumerate((18, 23, 29, 36, 44, 53, 63)):
                    detector.update(rectangle(width=size, height=size), index * 0.1)
                    result = self.score_track(
                        detector, (55, 30, 145, 120), track_id="parity"
                    )
                diagnostics = detector.score_diagnostics("parity")
                assert result is not None and diagnostics is not None
                return result, diagnostics

        numpy_result, numpy_diagnostics = run(scalar=False)
        scalar_result, scalar_diagnostics = run(scalar=True)
        self.assertAlmostEqual(
            numpy_result.looming_score, scalar_result.looming_score, places=6
        )
        self.assertAlmostEqual(numpy_result.confidence, scalar_result.confidence, places=6)
        self.assertAlmostEqual(
            numpy_result.angular_expansion_rate or 0.0,
            scalar_result.angular_expansion_rate or 0.0,
            places=6,
        )
        for field_name in (
            "interior_expansion",
            "interior_contraction",
            "surround_expansion",
            "surround_contraction",
            "residual_expansion",
            "normalized_drive",
            "population_support",
            "directional_confidence",
            "gf_accumulator",
        ):
            self.assertAlmostEqual(
                getattr(numpy_diagnostics, field_name),
                getattr(scalar_diagnostics, field_name),
                places=6,
            )
        for field_name in (
            "current_positive",
            "score_threshold_passed",
            "confidence_threshold_passed",
            "persistence_threshold_passed",
        ):
            self.assertEqual(
                getattr(numpy_diagnostics, field_name),
                getattr(scalar_diagnostics, field_name),
            )

    def test_numpy_backend_and_real_dt_temporal_alpha_are_exposed(self) -> None:
        short_dt = self.detector(temporal_time_constant_seconds=0.05)
        long_dt = self.detector(temporal_time_constant_seconds=0.05)
        short_dt.update(blank(), 0.0)
        short_dt.update(blank(), 0.01)
        long_dt.update(blank(), 0.0)
        long_dt.update(blank(), 0.10)

        self.assertEqual(short_dt.compute_backend, "numpy")
        self.assertGreater(long_dt.last_temporal_alpha, short_dt.last_temporal_alpha)
        self.assertAlmostEqual(
            short_dt.last_temporal_alpha,
            1.0 - math.exp(-0.01 / 0.05),
            places=12,
        )

    def test_receptive_field_radius_controls_lplc2_not_emd_search(self) -> None:
        narrow = self.detector(receptive_field_radius_normalized=0.04, motion_search_radius=3)
        wide = self.detector(receptive_field_radius_normalized=0.12, motion_search_radius=3)

        self.assertEqual(narrow.config.motion_search_radius, wide.config.motion_search_radius)
        self.assertEqual(narrow.lplc2_radius_pixels, 6)
        self.assertEqual(wide.lplc2_radius_pixels, 18)
        for index, size in enumerate((20, 25, 31, 38, 46)):
            frame = rectangle(width=size, height=size)
            narrow.update(frame, index * 0.1)
            wide.update(frame, index * 0.1)
            self.score_track(narrow, (65, 40, 135, 110), track_id="narrow")
            self.score_track(wide, (65, 40, 135, 110), track_id="wide")
        narrow_response = narrow.directional_response((65, 40, 135, 110))
        wide_response = wide.directional_response((65, 40, 135, 110))
        self.assertNotAlmostEqual(
            narrow_response["radial_expansion"],
            wide_response["radial_expansion"],
            places=4,
        )

    def test_ablation_switches_and_stage_timings_are_explicit(self) -> None:
        config = LoomingConfig(
            use_multiplicative_integration=False,
            use_population_voting=False,
            use_gf_accumulation=False,
            use_local_surround_normalization=False,
            use_optical_flow_divergence=True,
        )
        detector = LoomingDetector(config)
        detector.update(rectangle(width=20, height=20), 0.0, in_ego_path=True)
        detector.update(rectangle(width=28, height=28), 0.1, in_ego_path=True)
        detector.update(rectangle(width=38, height=38), 0.2, in_ego_path=True)
        self.score_track(detector, (60, 35, 140, 115))

        self.assertEqual(
            set(detector.last_stage_timings_ms),
            {"preprocess", "emd", "lplc2", "gf"},
        )
        for duration in detector.last_stage_timings_ms.values():
            self.assertGreaterEqual(duration, 0.0)
            self.assertTrue(math.isfinite(duration))
        self.assertGreater(detector.last_stage_timings_ms["preprocess"], 0.0)
        self.assertGreater(detector.last_stage_timings_ms["emd"], 0.0)
        self.assertGreater(detector.last_stage_timings_ms["lplc2"], 0.0)
        self.assertGreater(detector.last_stage_timings_ms["gf"], 0.0)

    def test_optical_flow_ablation_bypasses_correlation_emd(self) -> None:
        detector = self.detector(use_optical_flow_divergence=True)
        detector.update(textured_rectangle(center_x=88, center_y=75, width=32, height=28), 0.0)
        with patch(
            "adas_baselines.depth.looming._correlation_motion",
            side_effect=AssertionError("correlation EMD must be bypassed"),
        ):
            detector.update(
                textured_rectangle(center_x=91, center_y=75, width=32, height=28),
                0.1,
            )
        self.assertEqual(detector.last_motion_method, "normal_flow_divergence")

    def test_no_population_voting_removes_support_from_score_and_confidence(self) -> None:
        shared = {
            "use_gf_accumulation": False,
            "use_local_surround_normalization": False,
            "receptive_field_radius_normalized": 0.01,
        }
        voted = self.detector(use_population_voting=True, **shared)
        unvoted = self.detector(use_population_voting=False, **shared)
        voted_result: LoomingObservation | None = None
        unvoted_result: LoomingObservation | None = None
        for index, size in enumerate((10, 12, 14, 16)):
            frame = rectangle(width=size, height=size)
            voted.update(frame, index * 0.1)
            unvoted.update(frame, index * 0.1)
            voted_result = self.score_track(voted, (0, 0, 200, 150), track_id="voted")
            unvoted_result = self.score_track(
                unvoted, (0, 0, 200, 150), track_id="unvoted"
            )
        assert voted_result is not None and unvoted_result is not None
        self.assertGreater(unvoted_result.looming_score, voted_result.looming_score)
        self.assertGreater(unvoted_result.confidence, voted_result.confidence)

    def test_no_population_voting_ignores_surround_population_in_confidence(self) -> None:
        detector = self.detector(
            use_population_voting=False,
            use_gf_accumulation=False,
            use_local_surround_normalization=True,
            receptive_field_radius_normalized=0.01,
            high_score_threshold=0.01,
            minimum_confidence=0.001,
        )
        positive_observations: list[LoomingObservation] = []
        for index, scale in enumerate((0, 2, 4, 6, 8)):
            frame = rectangle(width=80 + scale * 2, height=80 + scale * 2, value=90.0)
            inner = rectangle(width=24 + scale, height=24 + scale, value=230.0)
            for y in range(HEIGHT):
                for x in range(WIDTH):
                    if inner[y][x] > 0:
                        frame[y][x] = inner[y][x]
            detector.update(frame, index * 0.1)
            observation = self.score_track(detector, (82, 57, 118, 93), track_id="no-vote")
            if (observation.angular_expansion_rate or 0.0) > 0.0:
                positive_observations.append(observation)

        self.assertTrue(positive_observations)
        self.assertTrue(all(item.confidence > 0.0 for item in positive_observations))

    def test_candidate_persistence_counts_are_evaluable_but_two_is_safety_ineligible(self) -> None:
        for count in (2, 3, 5):
            self.assertEqual(LoomingConfig(persistence_required=count).persistence_required, count)
        with self.assertRaisesRegex(ValueError, "2, 3, or 5"):
            LoomingConfig(persistence_required=4)

        detector = self.detector(
            persistence_required=2,
            high_score_threshold=0.02,
            minimum_confidence=0.005,
        )
        result: LoomingObservation | None = None
        for index, size in enumerate((18, 23, 29, 36, 44, 53)):
            detector.update(rectangle(width=size, height=size), index * 0.1)
            result = self.score_track(detector, (55, 30, 145, 120))
        assert result is not None
        self.assertEqual(result.reason, "looming_candidate_unsafe")
        self.assertEqual(fuse_looming_warning("safe", result).fused_warning, "safe")

    def test_all_four_cardinal_emd_directions(self) -> None:
        cases = {
            "right": ((82, 75), (84, 75), (86, 75), (88, 75)),
            "left": ((118, 75), (116, 75), (114, 75), (112, 75)),
            "down": ((100, 57), (100, 59), (100, 61), (100, 63)),
            "up": ((100, 93), (100, 91), (100, 89), (100, 87)),
        }
        opposites = {"right": "left", "left": "right", "down": "up", "up": "down"}
        for direction, centers in cases.items():
            with self.subTest(direction=direction):
                detector = self.detector()
                for index, (center_x, center_y) in enumerate(centers):
                    detector.update(
                        textured_rectangle(
                            center_x=center_x,
                            center_y=center_y,
                            width=32,
                            height=28,
                        ),
                        index * 0.1,
                    )
                response = detector.directional_response((55, 35, 145, 115))
                self.assertGreater(response[direction], response[opposites[direction]] * 1.5)
                self.assertGreater(response[direction], 0.0)

    def test_rightward_translation_has_right_cardinal_emd_response(self) -> None:
        detector = self.detector()
        for index, center_x in enumerate((82, 84, 86, 88)):
            detector.update(textured_rectangle(center_x=center_x, center_y=75, width=32, height=28), index * 0.1)
        response = detector.directional_response((60, 50, 115, 100))
        self.assertGreater(response["right"], response["left"] * 1.5)
        self.assertGreater(response["right"], response["up"])
        self.assertGreater(response["right"], 0.0)

    def test_global_unknown_or_outside_path_does_not_advance_history(self) -> None:
        detector = self.detector(high_score_threshold=0.02, minimum_confidence=0.005)
        for index, size in enumerate((12, 16, 20, 24, 28, 32)):
            path = None if index % 2 == 0 else False
            observation = detector.update(rectangle(width=size, height=size), index * 0.1, in_ego_path=path)
            self.assertIn(observation.reason, {"unknown_ego_path", "outside_ego_path"})
            self.assertEqual(observation.looming_score, 0.0)

        first_true = detector.update(rectangle(width=36, height=36), 0.6, in_ego_path=True)
        self.assertNotIn(first_true.reason, {"looming_persistent", "looming_refractory"})
        result = first_true
        for index, size in enumerate((41, 46, 51, 56), start=7):
            result = detector.update(rectangle(width=size, height=size), index * 0.1, in_ego_path=True)
        self.assertIn(result.reason, {"looming_persistent", "looming_refractory"})

    def test_global_center_roi_uses_peripheral_motion_as_local_surround(self) -> None:
        center_detector = self.detector(high_score_threshold=0.02, minimum_confidence=0.005)
        peripheral_detector = self.detector(high_score_threshold=0.02, minimum_confidence=0.005)
        center_result: LoomingObservation | None = None
        peripheral_result: LoomingObservation | None = None
        for index, size in enumerate((18, 23, 29, 36, 44, 53, 63)):
            center_result = center_detector.update(
                rectangle(width=size, height=size), index * 0.1, in_ego_path=True
            )
            frame = rectangle(width=105 + size, height=75 + size, value=100.0)
            stable_center = rectangle(width=28, height=28, value=230.0)
            for y in range(HEIGHT):
                for x in range(WIDTH):
                    if stable_center[y][x] > 0:
                        frame[y][x] = stable_center[y][x]
            peripheral_result = peripheral_detector.update(frame, index * 0.1, in_ego_path=True)

        assert center_result is not None and peripheral_result is not None
        self.assertGreater(center_result.looming_score, peripheral_result.looming_score + 0.05)
        self.assertNotIn(peripheral_result.reason, {"looming_persistent", "looming_refractory"})

    def test_expansion_uses_opposing_radial_motion_and_population_vote(self) -> None:
        detector = self.detector()
        observations: list[LoomingObservation] = []
        for index, size in enumerate((20, 25, 30, 36, 43, 51)):
            detector.update(rectangle(width=size, height=size), index * 0.1)
            observations.append(self.score_track(detector, (65, 40, 135, 110)))
        result = observations[-1]
        response = detector.directional_response((65, 40, 135, 110))
        self.assertEqual(result.reason, "looming_persistent")
        self.assertGreater(result.looming_score, 0.18)
        self.assertGreater(result.confidence, 0.08)
        self.assertGreater(response["population_vote"], 0.0)
        self.assertGreater(response["radial_expansion"], response["radial_contraction"])

    def test_exact_rolling_three_of_five_requires_high_and_confident_frames(self) -> None:
        detector = self.detector(high_score_threshold=0.02, minimum_confidence=0.005)
        outcomes: list[LoomingObservation] = []
        for index, size in enumerate((20, 21, 28, 36, 37, 47)):
            detector.update(rectangle(width=size, height=size), index * 0.1)
            outcomes.append(self.score_track(detector, (65, 40, 135, 110)))
        self.assertNotEqual(outcomes[4].reason, "looming_persistent")
        self.assertEqual(outcomes[5].reason, "looming_persistent")

    def test_single_transient_never_fuses_to_rapid_approach(self) -> None:
        detector = self.detector()
        detector.update(rectangle(width=18, height=18), 0.0)
        detector.update(rectangle(width=42, height=42), 0.1)
        transient = self.score_track(detector, (65, 40, 135, 110))
        decision = fuse_looming_warning("safe", transient)
        self.assertNotEqual(transient.reason, "looming_persistent")
        self.assertEqual(decision.fused_warning, "safe")

    def test_missing_or_false_ego_path_is_unknown_and_resets_track_history(self) -> None:
        detector = self.detector()
        detector.update(rectangle(width=20, height=20), 0.0)
        detector.update(rectangle(width=28, height=28), 0.1)
        self.score_track(detector, (65, 40, 135, 110))
        detector.update(rectangle(width=36, height=36), 0.2)
        missing = self.score_track(detector, (65, 40, 135, 110), in_ego_path=None)
        detector.update(rectangle(width=44, height=44), 0.3)
        outside = self.score_track(detector, (65, 40, 135, 110), in_ego_path=False)
        detector.update(rectangle(width=52, height=52), 0.4)
        fresh_again = self.score_track(detector, (65, 40, 135, 110))
        self.assertEqual(missing.reason, "unknown_ego_path")
        self.assertEqual(outside.reason, "outside_ego_path")
        self.assertEqual(missing.confidence, 0.0)
        self.assertNotEqual(fresh_again.reason, "looming_persistent")

    def test_fusion_checks_ego_path_independently_of_reason(self) -> None:
        observations = (
            LoomingObservation(2.0, "car", 0.9, 0.9, 0.8, None, "looming_persistent"),
            LoomingObservation(2.0, "car", 0.9, 0.9, 0.8, False, "looming_persistent"),
            LoomingObservation(2.0, None, 0.9, 0.9, 0.8, None, "looming_persistent"),
        )
        for observation in observations:
            self.assertEqual(fuse_looming_warning("safe", observation).fused_warning, "unknown")
        self.assertEqual(fuse_looming_warning("warning", observations[-1]).fused_warning, "warning")

    def test_freshness_and_association_are_explicit_tri_state_and_fail_closed(self) -> None:
        detector = self.detector()
        detector.update(rectangle(width=20, height=20), 0.0)
        detector.update(rectangle(width=30, height=30), 0.1)
        unknown_freshness = self.score_track(detector, (65, 40, 135, 110), fresh=None)
        stale = self.score_track(detector, (65, 40, 135, 110), fresh=False)
        unknown_association = self.score_track(detector, (65, 40, 135, 110), association_stable=None)
        unstable = self.score_track(detector, (65, 40, 135, 110), association_stable=False)
        self.assertEqual(unknown_freshness.reason, "unknown_track_freshness")
        self.assertEqual(stale.reason, "stale_track")
        self.assertEqual(unknown_association.reason, "unknown_track_association")
        self.assertEqual(unstable.reason, "unstable_track_association")

    def test_invalid_frame_and_large_timestamp_gap_reset_temporal_and_track_state(self) -> None:
        detector = self.detector()
        detector.update(rectangle(width=20, height=20), 0.0)
        detector.update(rectangle(width=28, height=28), 0.1)
        self.score_track(detector, (65, 40, 135, 110))
        invalid = detector.update(blank(), 0.2, camera_valid=False)
        after_invalid = detector.update(rectangle(width=40, height=40), 0.3)
        after_gap = detector.update(rectangle(width=50, height=50), 2.0)
        self.assertEqual(invalid.reason, "invalid_camera")
        self.assertEqual(after_invalid.reason, "unknown_ego_path")
        self.assertEqual(after_gap.reason, "timestamp_gap")
        self.assertEqual(detector.motion_computation_count, 1)

    def test_track_switch_does_not_share_rolling_evidence(self) -> None:
        detector = self.detector()
        detector.update(rectangle(width=18, height=18), 0.0)
        for index, size in enumerate((26, 35), start=1):
            detector.update(rectangle(width=size, height=size), index * 0.1)
            self.score_track(detector, (65, 40, 135, 110), track_id="a")
        detector.update(rectangle(width=46, height=46), 0.3)
        switched = self.score_track(detector, (65, 40, 135, 110), track_id="b")
        self.assertNotEqual(switched.reason, "looming_persistent")

    def test_omitted_track_frame_breaks_direct_scoring_persistence(self) -> None:
        detector = self.detector(high_score_threshold=0.02, minimum_confidence=0.005)
        result: LoomingObservation | None = None
        for index, size in enumerate((18, 23, 29, 36)):
            detector.update(rectangle(width=size, height=size), index * 0.1)
            result = self.score_track(detector, (55, 30, 145, 120), track_id="occluded")
        detector.update(rectangle(width=44, height=44), 0.4)  # Track omitted for one frame.
        for index, size in enumerate((53, 63), start=5):
            detector.update(rectangle(width=size, height=size), index * 0.1)
            result = self.score_track(detector, (55, 30, 145, 120), track_id="occluded")
        assert result is not None
        self.assertNotIn(result.reason, {"looming_persistent", "looming_refractory"})

    def test_score_regions_clears_omitted_track_state(self) -> None:
        detector = self.detector(high_score_threshold=0.02, minimum_confidence=0.005)
        metadata = {
            "in_ego_path": {"car": True},
            "fresh": {"car": True},
            "association_stable": {"car": True},
        }
        result: LoomingObservation | None = None
        for index, size in enumerate((18, 23, 29, 36)):
            detector.update(rectangle(width=size, height=size), index * 0.1)
            result = detector.score_regions({"car": (55, 30, 145, 120)}, **metadata)["car"]
        detector.update(rectangle(width=44, height=44), 0.4)
        self.assertEqual(detector.score_regions({}, **metadata), {})
        for index, size in enumerate((53, 63), start=5):
            detector.update(rectangle(width=size, height=size), index * 0.1)
            result = detector.score_regions({"car": (55, 30, 145, 120)}, **metadata)["car"]
        assert result is not None
        self.assertNotIn(result.reason, {"looming_persistent", "looming_refractory"})

    def test_repeated_same_frame_scoring_does_not_create_votes(self) -> None:
        detector = self.detector(high_score_threshold=0.01, minimum_confidence=0.001)
        detector.update(rectangle(width=18, height=18), 0.0)
        detector.update(rectangle(width=32, height=32), 0.1)
        detector.update(rectangle(width=50, height=50), 0.2)

        observations = [
            self.score_track(
                detector,
                (55 - offset, 30 - offset, 145 + offset, 120 + offset),
                track_id="same-frame",
            )
            for offset in range(5)
        ]

        self.assertTrue(all(item == observations[0] for item in observations))
        self.assertNotIn(observations[-1].reason, {"looming_persistent", "looming_refractory"})

    def test_local_surround_subtracts_scene_wide_radial_expansion(self) -> None:
        detector = self.detector()
        result: LoomingObservation | None = None
        for index, scale in enumerate((0, 2, 4, 6, 8, 10)):
            frame = rectangle(width=80 + scale * 2, height=80 + scale * 2, value=90.0)
            inner_frame = rectangle(width=24 + scale, height=24 + scale, value=230.0)
            for y in range(HEIGHT):
                for x in range(WIDTH):
                    if inner_frame[y][x] > 0:
                        frame[y][x] = inner_frame[y][x]
            detector.update(frame, index * 0.1)
            result = self.score_track(detector, (82, 57, 118, 93))
        assert result is not None
        self.assertLess(result.looming_score, detector.config.high_score_threshold)
        self.assertNotEqual(result.reason, "looming_persistent")

    def test_small_rotation_and_camera_shake_do_not_look_like_looming(self) -> None:
        base = textured_rectangle(center_x=100, center_y=75, width=54, height=42)
        rotation_detector = self.detector()
        shake_detector = self.detector()
        rotation_result: LoomingObservation | None = None
        shake_result: LoomingObservation | None = None
        for index, angle in enumerate((0.0, 1.5, 3.0, 1.5, 0.0, -1.5)):
            rotation_detector.update(rotate_about_center(base, angle), index * 0.1)
            rotation_result = self.score_track(rotation_detector, (60, 35, 140, 115))
        for index, offset in enumerate((0, 1, 2, 1, 0, -1)):
            shake_detector.update(textured_rectangle(center_x=100 + offset, center_y=75, width=54, height=42), index * 0.1)
            shake_result = self.score_track(shake_detector, (60, 35, 140, 115))
        assert rotation_result is not None and shake_result is not None
        self.assertNotEqual(rotation_result.reason, "looming_persistent")
        self.assertNotEqual(shake_result.reason, "looming_persistent")

    def test_approach_dominates_recession_brightness_flicker_and_textureless_works(self) -> None:
        def final_for(sizes: tuple[int, ...], backgrounds: tuple[float, ...] | None = None) -> LoomingObservation:
            detector = self.detector()
            result: LoomingObservation | None = None
            for index, size in enumerate(sizes):
                background = backgrounds[index] if backgrounds else 0.0
                value = min(255.0, background + 180) if backgrounds else 255.0
                detector.update(rectangle(width=size, height=size, value=value, background=background), index * 0.1)
                result = self.score_track(detector, (60, 35, 140, 115))
            assert result is not None
            return result
        approaching = final_for((18, 23, 29, 36, 44, 53, 63))
        receding = final_for((63, 53, 44, 36, 29, 23, 18))
        flicker = final_for((36, 36, 36, 36, 36, 36, 36), (0, 35, 0, 35, 0, 35, 0))
        self.assertIn(approaching.reason, {"looming_persistent", "looming_refractory"})
        self.assertGreater(approaching.looming_score, receding.looming_score + 0.1)
        self.assertGreater(approaching.looming_score, flicker.looming_score + 0.1)

    def test_approaching_circle_produces_persistent_looming(self) -> None:
        detector = self.detector(high_score_threshold=0.08, minimum_confidence=0.04)
        result: LoomingObservation | None = None
        for index, radius in enumerate((8, 11, 14, 18, 23, 29, 36)):
            detector.update(circle(radius=radius), index * 0.1)
            result = self.score_track(detector, (55, 30, 145, 120))
        assert result is not None
        self.assertIn(result.reason, {"looming_persistent", "looming_refractory"})
        self.assertGreater(result.angular_expansion_rate or 0.0, 0.0)

    def test_simultaneous_two_speed_objects_are_scored_independently(self) -> None:
        detector = self.detector(high_score_threshold=0.03, minimum_confidence=0.01)
        fast: LoomingObservation | None = None
        slow: LoomingObservation | None = None
        for index, (fast_size, slow_size) in enumerate(
            ((14, 18), (19, 20), (25, 22), (32, 24), (40, 26), (49, 28), (59, 30))
        ):
            detector.update(two_expanding_objects(fast_size, slow_size), index * 0.1)
            fast = self.score_track(detector, (20, 30, 95, 112), track_id="fast")
            slow = self.score_track(detector, (112, 48, 180, 116), track_id="slow")
        assert fast is not None and slow is not None
        self.assertGreater(fast.looming_score, slow.looming_score + 0.05)
        self.assertIn(fast.reason, {"looming_persistent", "looming_refractory"})

    def test_two_objects_reuse_one_motion_computation_per_frame(self) -> None:
        detector = self.detector()
        for index, (left_size, right_x) in enumerate(((20, 145), (28, 150), (38, 155))):
            detector.update(two_rectangles(left_size, right_x), index * 0.1, in_ego_path=True)
        global_observation = detector.score_global(in_ego_path=True)
        approaching = self.score_track(detector, (25, 30, 85, 90), track_id="near")
        translating = self.score_track(detector, (120, 65, 185, 120), track_id="side", in_ego_path=False)
        self.assertEqual(detector.motion_computation_count, 2)
        self.assertEqual(approaching.track_id, "near")
        self.assertIsNotNone(global_observation.angular_expansion_rate)
        self.assertEqual(translating.reason, "outside_ego_path")

    def test_source_coordinate_scaling_and_normalized_bounds_match(self) -> None:
        detector = self.detector()
        for index, size in enumerate((40, 55, 70, 88)):
            detector.update(rectangle(center_x=200, center_y=150, width=size, height=size, frame_width=400, frame_height=300), index * 0.1)
        source = self.score_track(detector, (120, 70, 280, 230), track_id="source")
        normalized = self.score_track(detector, (0.3, 70 / 300, 0.7, 230 / 300), track_id="normalized", normalized=True)
        self.assertAlmostEqual(source.looming_score, normalized.looming_score, places=12)
        self.assertAlmostEqual(source.confidence, normalized.confidence, places=12)

    def test_nonfinite_bad_bounds_and_timestamp_reversal_are_rejected_or_unknown(self) -> None:
        detector = self.detector()
        invalid_frame = blank()
        invalid_frame[10][10] = math.nan
        nonfinite = detector.update(invalid_frame, 0.0)
        self.assertEqual(nonfinite.reason, "invalid_camera")
        with self.assertRaisesRegex(ValueError, "timestamp_seconds"):
            self.detector().update(blank(), math.nan)
        detector.update(blank(), 1.0)
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            detector.update(blank(), 0.5)
        bad_bounds = self.score_track(detector, (-1, 0, 10, 10))
        self.assertEqual(bad_bounds.reason, "invalid_bounds")

    def test_tiny_timestamp_delta_fails_closed_without_overflow(self) -> None:
        detector = self.detector(minimum_delta_seconds=1e-5)
        detector.update(rectangle(width=20, height=20), 1.0, in_ego_path=True)

        result = detector.update(
            rectangle(width=30, height=30),
            1.0 + 1e-12,
            in_ego_path=True,
        )

        self.assertEqual(result.reason, "invalid_timestamp_delta")
        self.assertEqual(result.looming_score, 0.0)
        self.assertIsNone(result.angular_expansion_rate)

    def test_leaky_accumulator_adds_evidence_then_decays(self) -> None:
        detector = self.detector(high_score_threshold=0.95)
        detector.update(rectangle(width=18, height=18), 0.0)
        detector.update(rectangle(width=25, height=25), 0.1)
        first = self.score_track(detector, (65, 40, 135, 110))
        detector.update(rectangle(width=33, height=33), 0.2)
        added = self.score_track(detector, (65, 40, 135, 110))
        detector.update(rectangle(width=33, height=33), 0.3)
        decayed = self.score_track(detector, (65, 40, 135, 110))
        self.assertGreater(added.looming_score, first.looming_score)
        self.assertLess(decayed.looming_score, added.looming_score)

    def test_gf_accumulated_score_changes_persistence_behavior(self) -> None:
        accumulated = self.detector(
            use_gf_accumulation=True,
            high_score_threshold=0.90,
            minimum_confidence=0.05,
        )
        instantaneous = self.detector(
            use_gf_accumulation=False,
            high_score_threshold=0.90,
            minimum_confidence=0.05,
        )
        accumulated_result: LoomingObservation | None = None
        instantaneous_result: LoomingObservation | None = None
        for index, size in enumerate((18, 23, 29, 36, 44, 53, 63, 74)):
            frame = rectangle(width=size, height=size)
            accumulated.update(frame, index * 0.1)
            instantaneous.update(frame, index * 0.1)
            accumulated_result = self.score_track(
                accumulated, (55, 30, 145, 120), track_id="gf"
            )
            instantaneous_result = self.score_track(
                instantaneous, (55, 30, 145, 120), track_id="no-gf"
            )
        assert accumulated_result is not None and instantaneous_result is not None
        self.assertIn(
            accumulated_result.reason,
            {"looming_persistent", "looming_refractory"},
        )
        self.assertNotIn(
            instantaneous_result.reason,
            {"looming_persistent", "looming_refractory"},
        )

    def test_refractory_suppresses_repeat_cue_not_positive_rapid_approach(self) -> None:
        detector = self.detector(refractory_seconds=2.0)
        result: LoomingObservation | None = None
        for index, size in enumerate((18, 23, 29, 36, 44, 53, 63, 74)):
            detector.update(rectangle(width=size, height=size), index * 0.1)
            result = self.score_track(detector, (55, 30, 145, 120))
        assert result is not None
        self.assertEqual(result.reason, "looming_refractory")
        self.assertNotEqual(fuse_looming_warning("safe", result).fused_warning, "rapid_approach")

    def test_approach_then_recession_cannot_reuse_gf_votes_for_warning(self) -> None:
        detector = self.detector(high_score_threshold=0.02, minimum_confidence=0.005)
        for index, size in enumerate((18, 23, 29, 36, 44, 53, 63, 74)):
            detector.update(rectangle(width=size, height=size), index * 0.1)
            approach = self.score_track(detector, (55, 30, 145, 120), track_id="reversal")
        self.assertIn(approach.reason, {"looming_persistent", "looming_refractory"})

        nonexpanding: list[LoomingObservation] = []
        for index, size in enumerate((63, 53, 44, 36, 29), start=8):
            detector.update(rectangle(width=size, height=size), index * 0.1)
            observation = self.score_track(
                detector, (55, 30, 145, 120), track_id="reversal"
            )
            if (observation.angular_expansion_rate or 0.0) <= 0.0:
                nonexpanding.append(observation)

        self.assertTrue(nonexpanding)
        for observation in nonexpanding:
            self.assertNotIn(
                observation.reason,
                {"looming_persistent", "looming_refractory"},
            )
            self.assertEqual(
                fuse_looming_warning("safe", observation).fused_warning,
                "safe",
            )

    def test_fusion_preserves_baseline_and_only_persistent_in_path_escalates(self) -> None:
        persistent = LoomingObservation(2.0, "car", 0.8, 0.9, 0.7, True, "looming_persistent")
        collecting = LoomingObservation(2.0, "car", 0.8, 0.9, 0.7, True, "collecting_evidence")
        self.assertEqual(fuse_looming_warning("warning", collecting).fused_warning, "warning")
        self.assertEqual(fuse_looming_warning("caution", collecting).fused_warning, "caution")
        self.assertEqual(fuse_looming_warning("caution", persistent).fused_warning, "warning")
        qualitative = fuse_looming_warning("safe", persistent)
        self.assertEqual(qualitative.fused_warning, "rapid_approach")
        self.assertTrue(qualitative.qualitative_only)

    def test_results_are_deterministic_and_ttc_registry_unchanged(self) -> None:
        frames = [rectangle(width=size, height=size) for size in (20, 26, 33, 41)]
        def run() -> list[LoomingObservation]:
            detector = self.detector()
            result = []
            for index, frame in enumerate(frames):
                detector.update(frame, index * 0.1)
                result.append(self.score_track(detector, (65, 40, 135, 110)))
            return result
        self.assertEqual(run(), run())
        self.assertEqual(TTC_METHODS, ("finite_difference", "linear_regression", "theil_sen", "kalman_constant_velocity"))

    def test_v2_ego_estimates_four_cardinal_background_translations(self) -> None:
        base = road_texture()
        for offset_x, offset_y in ((-2, 0), (2, 0), (0, -2), (0, 2)):
            with self.subTest(offset_x=offset_x, offset_y=offset_y):
                detector = self.detector(confidence_model="residual_directional_v2")
                detector.update(base, 0.0, in_ego_path=True)
                detector.update(
                    translate_frame_wrapped(base, offset_x, offset_y),
                    0.1,
                    in_ego_path=True,
                )
                detector.update(
                    translate_frame_wrapped(base, 2 * offset_x, 2 * offset_y),
                    0.2,
                    in_ego_path=True,
                )
                observation = self.score_track(detector, (82, 57, 118, 93))
                diagnostics = detector.score_diagnostics("car")
                self.assertIsNotNone(diagnostics)
                assert diagnostics is not None
                self.assertTrue(diagnostics.ego_motion_valid)
                self.assertGreater(diagnostics.ego_motion_inlier_fraction, 0.4)
                expected_x = math.copysign(1.0, offset_x) if offset_x else 0.0
                expected_y = math.copysign(1.0, offset_y) if offset_y else 0.0
                if expected_x:
                    self.assertEqual(
                        math.copysign(1.0, diagnostics.ego_translation_x),
                        expected_x,
                    )
                else:
                    self.assertAlmostEqual(
                        diagnostics.ego_translation_x, 0.0, delta=0.01
                    )
                if expected_y:
                    self.assertEqual(
                        math.copysign(1.0, diagnostics.ego_translation_y),
                        expected_y,
                    )
                else:
                    self.assertAlmostEqual(
                        diagnostics.ego_translation_y, 0.0, delta=0.01
                    )
                self.assertNotEqual(observation.reason, "looming_persistent")
                self.assertEqual(
                    fuse_looming_warning("safe", observation).fused_warning,
                    "safe",
                )

    def test_v2_ego_rotation_both_directions_and_shake_do_not_emit_cues(self) -> None:
        base = road_texture()
        direction_rates: list[float] = []
        cue_reasons = {
            "looming_candidate_unsafe",
            "looming_persistent",
            "looming_refractory",
        }
        for direction in (1.0, -1.0):
            detector = self.detector(
                confidence_model="residual_directional_v2",
                high_score_threshold=0.08,
                minimum_confidence=0.15,
            )
            detector.update(base, 0.0, in_ego_path=True)
            first_rotation_rate: float | None = None
            angles = (0.0, 2.0, 4.0, 6.0, 4.0, 2.0, 0.0)
            shakes = (0, 1, 2, 1, 0, -1, -2)
            for index, angle in enumerate(angles):
                frame = translate_frame_wrapped(
                    rotate_about_center(base, direction * angle), shakes[index],
                    -shakes[index] // 2,
                )
                detector.update(frame, (index + 1) * 0.1, in_ego_path=True)
                observation = self.score_track(detector, (82, 57, 118, 93))
                self.assertNotIn(observation.reason, cue_reasons)
                self.assertNotEqual(
                    fuse_looming_warning("safe", observation).fused_warning,
                    "rapid_approach",
                )
                diagnostics = detector.score_diagnostics("car")
                self.assertIsNotNone(diagnostics)
                assert diagnostics is not None
                self.assertTrue(diagnostics.ego_motion_valid)
                if index == 2:
                    first_rotation_rate = diagnostics.ego_rotation_rate
            assert first_rotation_rate is not None
            self.assertGreater(abs(first_rotation_rate), 1e-7)
            direction_rates.append(first_rotation_rate)
        self.assertLess(direction_rates[0] * direction_rates[1], 0.0)

    def test_v2_forward_radial_expansion_survives_ego_compensation(self) -> None:
        detector = self.detector(confidence_model="residual_directional_v2")
        background = road_texture()
        observation: LoomingObservation | None = None
        for index, size in enumerate((18, 23, 29, 36, 44, 53, 63)):
            frame = scene_with_objects(background, [(100, 75, size, size)])
            detector.update(frame, index * 0.1, in_ego_path=True)
            bounds = (100 - size // 2 - 5, 75 - size // 2 - 5, 100 + size // 2 + 5, 75 + size // 2 + 5)
            observation = self.score_track(detector, bounds, track_id="approach")
        diagnostics = detector.score_diagnostics("approach")
        self.assertIsNotNone(observation)
        self.assertIsNotNone(diagnostics)
        assert observation is not None and diagnostics is not None
        self.assertTrue(diagnostics.ego_motion_valid)
        self.assertGreater(diagnostics.raw_radial_expansion, 0.0)
        self.assertGreater(diagnostics.compensated_radial_expansion, 0.0)
        self.assertGreaterEqual(
            diagnostics.compensated_radial_expansion,
            diagnostics.raw_radial_expansion * 0.6,
        )

    def test_v2_approach_remains_detectable_on_rotating_background(self) -> None:
        detector = self.detector(
            confidence_model="residual_directional_v2",
            high_score_threshold=0.08,
            minimum_confidence=0.08,
        )
        background = road_texture()
        observation: LoomingObservation | None = None
        cue_observed = False
        for index, (size, angle) in enumerate(
            zip((18, 23, 29, 36, 44, 53, 63), (0.0, 1.5, 3.0, 4.5, 6.0, 7.5, 9.0))
        ):
            frame = rotate_about_center(
                scene_with_objects(background, [(100, 75, size, size)]), angle
            )
            detector.update(frame, index * 0.1, in_ego_path=True)
            bounds = (100 - size // 2 - 7, 75 - size // 2 - 7, 100 + size // 2 + 7, 75 + size // 2 + 7)
            observation = self.score_track(detector, bounds, track_id="approach-rotating")
            cue_observed |= observation.reason in {
                "looming_persistent",
                "looming_refractory",
            }
        diagnostics = detector.score_diagnostics("approach-rotating")
        self.assertIsNotNone(observation)
        self.assertIsNotNone(diagnostics)
        assert observation is not None and diagnostics is not None
        self.assertTrue(diagnostics.ego_motion_valid)
        self.assertGreater(abs(diagnostics.ego_rotation_rate), 1e-7)
        self.assertGreater(diagnostics.compensated_radial_expansion, 0.0)
        self.assertTrue(cue_observed)
        self.assertIn(observation.reason, {"looming_persistent", "looming_refractory"})

    def test_v2_two_objects_remain_detectable_with_camera_shake(self) -> None:
        detector = self.detector(
            confidence_model="residual_directional_v2",
            high_score_threshold=0.08,
            minimum_confidence=0.08,
        )
        background = road_texture()
        observations: dict[str, LoomingObservation] = {}
        cue_observed: set[str] = set()
        sizes = (18, 23, 29, 36, 44, 53, 63)
        shakes = (0, 1, 2, 1, 0, -1, -2)
        for index, (size, shake) in enumerate(zip(sizes, shakes)):
            frame = scene_with_objects(
                background,
                [(70, 75, size, size), (130, 75, size, size)],
            )
            frame = translate_frame_wrapped(frame, shake, -shake // 2)
            detector.update(frame, index * 0.1, in_ego_path=True)
            regions = {
                "left": (35, 40, 105, 110),
                "right": (95, 40, 165, 110),
            }
            observations = detector.score_regions(
                regions,
                in_ego_path={"left": True, "right": True},
                fresh={"left": True, "right": True},
                association_stable={"left": True, "right": True},
            )
            cue_observed.update(
                track_id
                for track_id, observation in observations.items()
                if observation.reason in {"looming_persistent", "looming_refractory"}
            )
        for track_id, observation in observations.items():
            with self.subTest(track_id=track_id):
                diagnostics = detector.score_diagnostics(track_id)
                self.assertIsNotNone(diagnostics)
                assert diagnostics is not None
                self.assertTrue(diagnostics.ego_motion_valid)
                self.assertGreater(diagnostics.raw_radial_expansion, 0.0)
                self.assertGreaterEqual(diagnostics.compensated_radial_expansion, 0.0)
                self.assertNotEqual(observation.reason, "unknown_ego_motion")
        self.assertTrue(cue_observed)

    def test_v2_invalid_or_ill_conditioned_ego_fit_abstains(self) -> None:
        cue_reasons = {
            "looming_candidate_unsafe",
            "looming_persistent",
            "looming_refractory",
        }
        textureless = self.detector(
            confidence_model="residual_directional_v2",
            high_score_threshold=0.08,
            minimum_confidence=0.15,
        )
        observation: LoomingObservation | None = None
        for index, size in enumerate((18, 24, 31, 39, 48, 58)):
            frame = scene_with_objects(blank(35.0), [(100, 75, size, size)])
            textureless.update(frame, index * 0.1, in_ego_path=True)
            observation = self.score_track(
                textureless,
                (100 - size // 2 - 5, 75 - size // 2 - 5, 100 + size // 2 + 5, 75 + size // 2 + 5),
                track_id="textureless",
            )
        diagnostics = textureless.score_diagnostics("textureless")
        self.assertIsNotNone(observation)
        self.assertIsNotNone(diagnostics)
        assert observation is not None and diagnostics is not None
        self.assertNotIn(observation.reason, cue_reasons)
        self.assertEqual(observation.reason, "unknown_ego_motion")
        self.assertFalse(diagnostics.ego_motion_valid)
        self.assertTrue(diagnostics.abstention_reason)
        self.assertEqual(
            fuse_looming_warning("warning", observation).fused_warning,
            "warning",
        )

        ill_conditioned = self.detector(confidence_model="residual_directional_v2")
        ill_conditioned.update(road_texture(), 0.0, in_ego_path=True)
        ill_conditioned.update(
            translate_frame_wrapped(road_texture(), 1, 0), 0.1, in_ego_path=True
        )
        full_frame = self.score_track(
            ill_conditioned,
            (0, 0, WIDTH, HEIGHT),
            track_id="no-background",
        )
        diagnostics = ill_conditioned.score_diagnostics("no-background")
        self.assertEqual(full_frame.reason, "unknown_ego_motion")
        self.assertIsNotNone(diagnostics)
        assert diagnostics is not None
        self.assertFalse(diagnostics.ego_motion_valid)
        self.assertTrue(diagnostics.abstention_reason)

    def test_v2_lowest_threshold_background_translation_has_no_cue(self) -> None:
        detector = self.detector(
            confidence_model="residual_directional_v2",
            high_score_threshold=0.08,
            minimum_confidence=0.15,
        )
        base = road_texture()
        cue_reasons = {
            "looming_candidate_unsafe",
            "looming_persistent",
            "looming_refractory",
        }
        observation: LoomingObservation | None = None
        for index, offset in enumerate((0, 1, 2, 3, 2, 1, 0, -1)):
            detector.update(
                translate_frame_wrapped(base, offset, -offset // 2),
                index * 0.1,
                in_ego_path=True,
            )
            observation = self.score_track(detector, (82, 57, 118, 93))
            self.assertNotIn(observation.reason, cue_reasons)
            self.assertNotEqual(
                fuse_looming_warning("safe", observation).fused_warning,
                "rapid_approach",
            )
        diagnostics = detector.score_diagnostics("car")
        self.assertIsNotNone(observation)
        self.assertIsNotNone(diagnostics)
        assert diagnostics is not None
        self.assertTrue(diagnostics.ego_motion_valid)

    def test_v2_ego_compensation_stays_under_ten_milliseconds(self) -> None:
        detector = self.detector(confidence_model="residual_directional_v2")
        base = road_texture()
        elapsed_ms: list[float] = []
        for index in range(18):
            frame = translate_frame_wrapped(base, index % 3 - 1, (index % 5) - 2)
            started = time.perf_counter()
            detector.update(frame, index * 0.1, in_ego_path=True)
            self.score_track(detector, (82, 57, 118, 93))
            elapsed_ms.append((time.perf_counter() - started) * 1000.0)
        p95_ms = sorted(elapsed_ms)[math.ceil(0.95 * len(elapsed_ms)) - 1]
        # 10 ms is the budget on the team PC; shared CI runners are slower and noisier, so CI only catches large regressions
        limit_ms = 25.0 if os.environ.get("CI") else 10.0
        self.assertLessEqual(p95_ms, limit_ms, f"R1 detector p95 was {p95_ms:.3f} ms (limit {limit_ms} ms)")

    def test_v1_diagnostics_leave_ego_compensation_disabled(self) -> None:
        detector = self.detector()
        for index, size in enumerate((18, 24, 31, 39)):
            detector.update(rectangle(width=size, height=size), index * 0.1)
            self.score_track(detector, (60, 35, 140, 115), track_id="legacy")
        diagnostics = detector.score_diagnostics("legacy")
        self.assertIsNotNone(diagnostics)
        assert diagnostics is not None
        self.assertFalse(diagnostics.ego_motion_valid)
        self.assertEqual(diagnostics.ego_translation_x, 0.0)
        self.assertEqual(diagnostics.ego_translation_y, 0.0)
        self.assertEqual(diagnostics.ego_rotation_rate, 0.0)
        self.assertEqual(diagnostics.abstention_reason, "disabled_v1")


if __name__ == "__main__":
    unittest.main()
