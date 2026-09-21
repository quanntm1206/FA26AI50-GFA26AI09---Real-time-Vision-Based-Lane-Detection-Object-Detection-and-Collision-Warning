import math
import unittest

from adas_baselines.depth.metrics import (
    compute_depth_metrics,
    compute_object_distance_mae,
    object_distance_median,
)


class DepthMetricsTests(unittest.TestCase):
    def test_perfect_prediction_has_zero_error(self) -> None:
        metrics = compute_depth_metrics(
            prediction=[[1.0, 2.0], [4.0, 8.0]],
            ground_truth=[[1.0, 2.0], [4.0, 8.0]],
        )

        self.assertEqual(metrics["valid_pixels"], 4)
        self.assertAlmostEqual(metrics["abs_rel"], 0.0)
        self.assertAlmostEqual(metrics["rmse"], 0.0)
        self.assertAlmostEqual(metrics["delta1"], 1.0)

    def test_invalid_depth_values_are_ignored(self) -> None:
        metrics = compute_depth_metrics(
            prediction=[[1.0, float("nan")], [3.0, 4.0]],
            ground_truth=[[1.0, 2.0], [0.0, 4.0]],
        )

        self.assertEqual(metrics["valid_pixels"], 2)
        self.assertAlmostEqual(metrics["valid_ratio"], 2 / 3)
        self.assertAlmostEqual(metrics["rmse"], 0.0)

    def test_depth_metrics_reject_equal_length_different_shapes(self) -> None:
        with self.assertRaisesRegex(ValueError, "identical shapes"):
            compute_depth_metrics([[1.0, 2.0, 3.0, 4.0]], [[1.0, 2.0], [3.0, 4.0]])

    def test_object_distance_uses_valid_median_inside_clipped_bbox(self) -> None:
        distance = object_distance_median(
            depth_map=[[1.0, 2.0, 100.0], [3.0, 4.0, math.nan]],
            bbox_xyxy=(-2.0, 0.0, 2.0, 2.0),
        )

        self.assertAlmostEqual(distance, 2.5)

    def test_object_distance_mae_reports_matched_metric_errors(self) -> None:
        result = compute_object_distance_mae([10.0, 14.0], [12.0, 11.0])

        self.assertEqual(result["count"], 2)
        self.assertAlmostEqual(result["mae_m"], 2.5)


if __name__ == "__main__":
    unittest.main()
