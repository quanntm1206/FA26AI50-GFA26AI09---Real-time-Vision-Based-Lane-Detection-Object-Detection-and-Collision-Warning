import unittest

from adas_baselines.depth.ttc import (
    TTC_METHODS,
    DistanceObservation,
    classify_warning,
    compute_ttc_mae,
    estimate_ttc,
)


class TtcTests(unittest.TestCase):
    def test_closing_object_returns_finite_ttc(self) -> None:
        estimate = estimate_ttc(
            [DistanceObservation(0.0, 20.0), DistanceObservation(1.0, 15.0)]
        )

        self.assertAlmostEqual(estimate.relative_speed_mps, 5.0)
        self.assertAlmostEqual(estimate.ttc_seconds, 3.0)
        self.assertEqual(estimate.reason, "closing")

    def test_receding_object_has_null_ttc(self) -> None:
        estimate = estimate_ttc(
            [DistanceObservation(0.0, 10.0), DistanceObservation(1.0, 12.0)]
        )

        self.assertIsNone(estimate.ttc_seconds)
        self.assertEqual(estimate.reason, "not_closing")

    def test_all_research_methods_return_finite_ttc_for_clean_closing_history(self) -> None:
        observations = [
            DistanceObservation(0.0, 20.0),
            DistanceObservation(1.0, 18.0),
            DistanceObservation(2.0, 16.0),
            DistanceObservation(3.0, 14.0),
        ]

        self.assertEqual(
            TTC_METHODS,
            ("finite_difference", "linear_regression", "theil_sen", "kalman_constant_velocity"),
        )
        for method in TTC_METHODS:
            with self.subTest(method=method):
                estimate = estimate_ttc(observations, method=method)
                self.assertGreater(estimate.relative_speed_mps, 0)
                self.assertIsNotNone(estimate.ttc_seconds)

    def test_theil_sen_is_robust_to_one_distance_outlier(self) -> None:
        observations = [
            DistanceObservation(0.0, 20.0),
            DistanceObservation(1.0, 18.0),
            DistanceObservation(2.0, 40.0),
            DistanceObservation(3.0, 14.0),
            DistanceObservation(4.0, 12.0),
        ]

        estimate = estimate_ttc(observations, method="theil_sen")

        self.assertAlmostEqual(estimate.relative_speed_mps, 2.0)
        self.assertAlmostEqual(estimate.ttc_seconds, 6.0)

    def test_unknown_ttc_method_fails_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, "unsupported TTC method"):
            estimate_ttc(
                [DistanceObservation(0.0, 20.0), DistanceObservation(1.0, 19.0)],
                method="oracle",
            )

    def test_requires_two_ordered_observations(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least two"):
            estimate_ttc([DistanceObservation(0.0, 10.0)])
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            estimate_ttc(
                [DistanceObservation(1.0, 10.0), DistanceObservation(1.0, 9.0)]
            )

    def test_warning_logic_respects_path_and_ttc_thresholds(self) -> None:
        self.assertEqual(classify_warning(distance_m=4.0, ttc_seconds=0.8, in_ego_path=False), "safe")
        self.assertEqual(classify_warning(distance_m=20.0, ttc_seconds=1.4, in_ego_path=True), "warning")
        self.assertEqual(classify_warning(distance_m=20.0, ttc_seconds=2.5, in_ego_path=True), "caution")
        self.assertEqual(classify_warning(distance_m=20.0, ttc_seconds=None, in_ego_path=True), "safe")

    def test_ttc_mae_ignores_pairs_without_finite_collision_time(self) -> None:
        result = compute_ttc_mae([2.0, None, 4.0], [1.0, 3.0, 5.0])

        self.assertEqual(result["count"], 2)
        self.assertAlmostEqual(result["mae_seconds"], 1.0)


if __name__ == "__main__":
    unittest.main()
