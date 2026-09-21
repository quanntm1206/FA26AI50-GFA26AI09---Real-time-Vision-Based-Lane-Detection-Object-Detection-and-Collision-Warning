import importlib
import unittest
from unittest.mock import patch

from adas_baselines.lane.canny_hough import CannyRoiHoughAdapter, segments_to_lane_estimate


class CannyHoughTests(unittest.TestCase):
    def test_segment_container_is_not_coerced_to_boolean(self):
        class ArrayLike(list):
            def __bool__(self):
                raise ValueError("ambiguous truth value")

        estimate = segments_to_lane_estimate(
            ArrayLike([[[20, 99, 45, 55]]]), width=100, height=100, roi_top=0.55
        )
        self.assertEqual(len(estimate.left), 2)

    def test_opencv_style_array_rows_are_supported(self):
        class ArrayRow:
            def __init__(self, values):
                self.values = values

            def __len__(self):
                return len(self.values)

            def __getitem__(self, index):
                return self.values[index]

        estimate = segments_to_lane_estimate(
            [ArrayRow([ArrayRow([20, 99, 45, 55])])], width=100, height=100, roi_top=0.55
        )
        self.assertEqual(len(estimate.left), 2)

    def test_segments_are_converted_to_normalized_left_and_right_lanes(self):
        estimate = segments_to_lane_estimate(
            [((20, 99), (45, 55)), ((80, 99), (55, 55))],
            width=100,
            height=100,
            roi_top=0.55,
        )

        self.assertEqual(len(estimate.left), 2)
        self.assertEqual(len(estimate.right), 2)
        for point in (*estimate.left, *estimate.right):
            self.assertGreaterEqual(point.x, 0.0)
            self.assertLessEqual(point.x, 1.0)
            self.assertGreaterEqual(point.y, 0.0)
            self.assertLessEqual(point.y, 1.0)

    def test_horizontal_and_wrong_side_segments_are_ignored(self):
        estimate = segments_to_lane_estimate(
            [((10, 90), (80, 90)), ((70, 99), (95, 55))],
            width=100,
            height=100,
            roi_top=0.55,
        )
        self.assertEqual(estimate.left, ())
        self.assertEqual(estimate.right, ())

    def test_missing_opencv_has_actionable_error(self):
        real_import = importlib.import_module

        def fail_cv2(name):
            if name == "cv2":
                raise ModuleNotFoundError("No module named 'cv2'")
            return real_import(name)

        with patch("adas_baselines.lane.canny_hough.importlib.import_module", side_effect=fail_cv2):
            with self.assertRaisesRegex(RuntimeError, "opencv-python"):
                CannyRoiHoughAdapter().load()


if __name__ == "__main__":
    unittest.main()
