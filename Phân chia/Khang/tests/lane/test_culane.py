import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from adas_baselines.lane.culane import (
    CULANE_OFFICIAL_TEST_SPLITS,
    CULaneEvaluationReport,
    CULaneManifest,
    CULaneParseError,
    parse_culane_evaluator_output,
)


class CULaneTests(unittest.TestCase):
    def test_official_test_split_paths_are_exposed_without_reading_dataset(self):
        self.assertEqual(
            set(CULANE_OFFICIAL_TEST_SPLITS),
            {"normal", "crowd", "highlight", "shadow", "no_line", "arrow", "curve", "crossroad", "night"},
        )
        self.assertEqual(CULANE_OFFICIAL_TEST_SPLITS["normal"].as_posix(), "list/test_split/test0_normal.txt")

    def test_manifest_parses_train_and_test_list_rows(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            list_file = root / "list.txt"
            list_file.write_text(
                "/clips/a.jpg /laneseg/a.png 1 0 1 0\n/clips/b.jpg\n",
                encoding="utf-8",
            )

            samples = CULaneManifest.from_official_list(list_file, dataset_root=root)

        self.assertEqual(len(samples), 2)
        self.assertEqual(samples[0].image_path, root / "clips/a.jpg")
        self.assertEqual(samples[0].segmentation_path, root / "laneseg/a.png")
        self.assertEqual(samples[0].lane_presence, (1, 0, 1, 0))
        self.assertIsNone(samples[1].segmentation_path)

    def test_manifest_rejects_invalid_presence_flags(self):
        with TemporaryDirectory() as tmp:
            list_file = Path(tmp) / "bad.txt"
            list_file.write_text("/a.jpg /a.png 1 2 0 1\n", encoding="utf-8")
            with self.assertRaises(CULaneParseError):
                CULaneManifest.from_official_list(list_file)

    def test_manifest_rejects_non_official_ground_truth_row_shape(self):
        with TemporaryDirectory() as tmp:
            list_file = Path(tmp) / "bad-shape.txt"
            list_file.write_text("/a.jpg /a.png 1 0 1\n", encoding="utf-8")
            with self.assertRaisesRegex(CULaneParseError, "four lane flags"):
                CULaneManifest.from_official_list(list_file)

    def test_official_evaluator_output_is_parsed_without_recomputation(self):
        output = """
        iou threshold: 0.5, lane width: 30
        tp: 123 fp: 7 fn: 10
        precision: 0.946154
        recall: 0.924812
        Fmeasure: 0.935361
        """

        metrics = parse_culane_evaluator_output(output)

        self.assertEqual((metrics.true_positives, metrics.false_positives, metrics.false_negatives), (123, 7, 10))
        self.assertAlmostEqual(metrics.precision, 0.946154)
        self.assertAlmostEqual(metrics.recall, 0.924812)
        self.assertAlmostEqual(metrics.f_measure, 0.935361)
        self.assertEqual(metrics.raw_output, output)

    def test_evaluator_parser_rejects_unrecognized_text(self):
        with self.assertRaises(CULaneParseError):
            parse_culane_evaluator_output("evaluation finished")

    def test_evaluator_parser_rejects_metric_outside_unit_interval(self):
        with self.assertRaises(CULaneParseError):
            parse_culane_evaluator_output("precision: 90")

    def test_per_scenario_report_preserves_official_values_and_aggregate(self):
        report = CULaneEvaluationReport.from_outputs(
            {
                "normal": "precision: 0.90\nrecall: 0.80\nFmeasure: 0.85\n",
                "night": "precision: 0.60\nrecall: 0.50\nFmeasure: 0.55\n",
                "aggregate": "tp: 10 fp: 2 fn: 3\nFmeasure: 0.77\n",
            }
        )

        payload = report.to_dict()
        self.assertEqual(payload["scenarios"]["normal"]["f_measure"], 0.85)
        self.assertEqual(payload["scenarios"]["night"]["f_measure"], 0.55)
        self.assertEqual(payload["aggregate"]["f_measure"], 0.77)
        self.assertNotIn("macro_average", payload)

    def test_per_scenario_report_rejects_unknown_scenario(self):
        with self.assertRaises(CULaneParseError):
            CULaneEvaluationReport.from_outputs({"made_up": "Fmeasure: 0.5"})

    def test_per_scenario_report_rejects_empty_input(self):
        with self.assertRaises(CULaneParseError):
            CULaneEvaluationReport.from_outputs({})


if __name__ == "__main__":
    unittest.main()
