import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from adas_baselines.contracts import ExperimentContext, RunManifest
from adas_baselines.manifests import build_manifest, build_run_manifest, sha256_file, validate_manifest_files, write_manifest


class ManifestTests(unittest.TestCase):
    @staticmethod
    def experiment():
        return ExperimentContext(
            "baseline", "tiny", "paper", "abc123", 42, "c" * 64, "dataset", "val",
            "d" * 64, 640, 384, {}, "cpu", "python-3.10", "requirements.lock",
            "2026-09-14T00:00:00Z", "2026-09-14T00:01:00Z",
        )

    def test_hash_and_manifest_are_deterministic_and_validate_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "frames.jsonl").write_text('{"frame_id":"1"}\n', encoding="utf-8")
            first = sha256_file(root / "frames.jsonl")
            second = sha256_file(root / "frames.jsonl")
            self.assertEqual(first, second)
            manifest = build_manifest(
                root,
                run_id="r1",
                created_at="2026-09-14T00:00:00Z",
                adapter="dummy",
                source="input.mp4",
                artifacts={"frames": "frames.jsonl"},
                experiment=self.experiment(),
            )
            self.assertEqual(manifest.file_hashes, {"frames.jsonl": first})
            path = write_manifest(root / "manifest.json", manifest)
            self.assertEqual(validate_manifest_files(path), [])
            (root / "frames.jsonl").write_text("changed\n", encoding="utf-8")
            self.assertEqual(validate_manifest_files(path), ["hash mismatch: frames.jsonl"])

    def test_cli_validates_frame_jsonl_and_reports_invalid_data(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frames.jsonl"
            path.write_text(json.dumps({"frame_id": "1", "timestamp_seconds": 0.0}) + "\n", encoding="utf-8")
            ok = subprocess.run(
                [sys.executable, "-m", "adas_baselines.cli", "validate", str(path)],
                capture_output=True,
                text=True,
                check=False,
                env={**os.environ, "PYTHONPATH": str(Path(__file__).parents[1] / "src")},
            )
            self.assertEqual(ok.returncode, 0, ok.stderr)
            path.write_text('{"frame_id":"1","timestamp_seconds":-1}\n', encoding="utf-8")
            bad = subprocess.run(
                [sys.executable, "-m", "adas_baselines.cli", "validate", str(path)],
                capture_output=True,
                text=True,
                check=False,
                env={**os.environ, "PYTHONPATH": str(Path(__file__).parents[1] / "src")},
            )
            self.assertNotEqual(bad.returncode, 0)

    def test_build_run_manifest_rejects_unsafe_paths_before_opening(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / "root"
            root.mkdir()
            outside = base / "outside.json"
            outside.write_text("secret", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "safe relative path"):
                build_run_manifest(
                    root,
                    run_id="r1",
                    created_at="2026-09-14T00:00:00Z",
                    adapter="dummy",
                    source="input.mp4",
                    artifacts={"outside": "../outside.json"},
                    experiment=self.experiment(),
                )

    def test_build_run_manifest_normalizes_backslashes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            nested = root / "nested"
            nested.mkdir()
            (nested / "frames.jsonl").write_text("{}\n", encoding="utf-8")
            manifest = build_run_manifest(
                root,
                run_id="r1",
                created_at="2026-09-14T00:00:00Z",
                adapter="dummy",
                source="input.mp4",
                artifacts={"frames": "nested\\frames.jsonl"},
                experiment=self.experiment(),
            )
            self.assertEqual(manifest.artifacts["frames"], "nested/frames.jsonl")
            self.assertIn("nested/frames.jsonl", manifest.file_hashes)

    def test_build_run_manifest_does_not_coerce_invalid_empty_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "frames.jsonl").write_text("{}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "metadata must be an object"):
                build_run_manifest(
                    root,
                    run_id="r1",
                    created_at="2026-09-14T00:00:00Z",
                    adapter="dummy",
                    source="input.mp4",
                    artifacts={"frames": "frames.jsonl"},
                    metadata=(),
                    experiment=self.experiment(),
                )


if __name__ == "__main__":
    unittest.main()
