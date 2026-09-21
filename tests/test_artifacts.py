import csv
import json
import tempfile
import unittest
from pathlib import Path

from adas_baselines.artifacts import ArtifactWriter
from adas_baselines.contracts import FrameRecord, RiskAssessment, Timing


class ArtifactTests(unittest.TestCase):
    def test_writer_emits_jsonl_summary_and_flat_csv(self):
        records = [
            FrameRecord("1", 0.0, risk=RiskAssessment("safe", 0.1, None), timing=Timing(1, 2, 3, fps=30, peak_vram_mb=500)),
            FrameRecord("2", 0.1, risk=RiskAssessment("warning", 0.8, 1.5), timing=Timing(2, 3, 4, fps=20, peak_vram_mb=700)),
        ]
        with tempfile.TemporaryDirectory() as directory:
            paths = ArtifactWriter(directory).write(records)
            lines = paths.frames_jsonl.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)
            self.assertIsNone(json.loads(lines[0])["risk"]["ttc_seconds"])
            summary = json.loads(paths.summary_json.read_text(encoding="utf-8"))
            self.assertEqual(summary["frame_count"], 2)
            self.assertEqual(summary["ttc"]["count"], 1)
            self.assertAlmostEqual(summary["timing"]["p95_total_ms"], 8.85)
            self.assertAlmostEqual(summary["timing"]["mean_fps"], 25.0)
            self.assertAlmostEqual(summary["timing"]["peak_vram_mb"], 700.0)
            with paths.frames_csv.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(rows[0]["ttc_seconds"], "")
            self.assertEqual(rows[1]["detection_count"], "0")
            self.assertEqual(rows[1]["peak_vram_mb"], "700.0")


if __name__ == "__main__":
    unittest.main()
