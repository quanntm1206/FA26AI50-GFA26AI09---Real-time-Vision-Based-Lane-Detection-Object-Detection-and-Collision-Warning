import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from adas_baselines.contracts import ExperimentContext, RunManifest
from adas_baselines.manifests import (
    EvidenceMetadata,
    build_manifest,
    build_run_manifest,
    evidence_from_manifest,
    load_manifest,
    sha256_file,
    validate_manifest_files,
    write_manifest,
    write_models_manifest,
)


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

    def test_evidence_metadata_is_nested_and_bound_to_declared_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "models").mkdir()
            detector = root / "models/detector.onnx"
            detector.write_bytes(b"detector")
            model = write_models_manifest(
                root,
                "models_manifest.json",
                {"detector": "models/detector.onnx"},
            )
            calibration = root / "calibration_profile.json"
            calibration.write_text('{"camera_id":"0"}\n', encoding="utf-8")
            evidence = EvidenceMetadata(
                evidence_domain="a73",
                ground_truth_type="none",
                claim_scope="quantitative",
                model_hash=sha256_file(model),
                calibration_hash=sha256_file(calibration),
                protocol_version="1.0",
            )

            manifest = build_run_manifest(
                root,
                run_id="a73-runtime-1",
                created_at="2026-09-26T00:00:00Z",
                adapter="android-a73",
                source="live-camera",
                artifacts={
                    "models": model.name,
                    "calibration": calibration.name,
                },
                experiment=self.experiment(),
                evidence=evidence,
            )
            path = write_manifest(root / "manifest.json", manifest)

            self.assertEqual(evidence_from_manifest(load_manifest(path)), evidence)
            self.assertEqual(validate_manifest_files(path), [])

    def test_evidence_metadata_rejects_domain_ground_truth_mismatch(self):
        with self.assertRaisesRegex(ValueError, "kitti evidence requires"):
            EvidenceMetadata(
                evidence_domain="kitti",
                ground_truth_type="simulator",
                claim_scope="quantitative",
                model_hash="a" * 64,
                calibration_hash=None,
                protocol_version="1.0",
            )
        with self.assertRaisesRegex(ValueError, "unsupported claim_scope for kitti"):
            EvidenceMetadata(
                evidence_domain="kitti",
                ground_truth_type="dataset",
                claim_scope="qualitative",
                model_hash="a" * 64,
                calibration_hash=None,
                protocol_version="1.0",
            )

    def test_evidence_metadata_rejects_unknown_fields_and_unbound_hashes(self):
        with self.assertRaisesRegex(ValueError, "unexpected"):
            EvidenceMetadata.from_dict(
                {
                    "evidence_domain": "carla",
                    "ground_truth_type": "simulator",
                    "claim_scope": "quantitative",
                    "model_hash": "a" * 64,
                    "calibration_hash": None,
                    "protocol_version": "1.0",
                    "notes": "not part of the contract",
                }
            )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "model.onnx"
            model.write_bytes(b"model")
            artifact = root / "predictions.json"
            artifact.write_text("{}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "model_hash must match"):
                build_run_manifest(
                    root,
                    run_id="carla-1",
                    created_at="2026-09-26T00:00:00Z",
                    adapter="carla",
                    source="simulation",
                    artifacts={"model": model.name, "predictions": artifact.name},
                    experiment=self.experiment(),
                    evidence=EvidenceMetadata(
                        evidence_domain="carla",
                        ground_truth_type="simulator",
                        claim_scope="quantitative",
                        model_hash=sha256_file(artifact),
                        calibration_hash=None,
                        protocol_version="1.0",
                    ),
                )

            with self.assertRaisesRegex(ValueError, "supplied through evidence"):
                build_run_manifest(
                    root,
                    run_id="raw-evidence",
                    created_at="2026-09-26T00:00:00Z",
                    adapter="carla",
                    source="simulation",
                    artifacts={"model": model.name},
                    experiment=self.experiment(),
                    metadata={"evidence": {"bad": "shape"}},
                )

    def test_models_manifest_is_deterministic_across_input_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "models").mkdir()
            (root / "models/detector.onnx").write_bytes(b"detector")
            (root / "models/lane.onnx").write_bytes(b"lane")

            first = write_models_manifest(
                root,
                "models_manifest.json",
                {
                    "lane": "models/lane.onnx",
                    "detector": "models/detector.onnx",
                },
            ).read_bytes()
            second = write_models_manifest(
                root,
                "models_manifest.json",
                {
                    "detector": "models/detector.onnx",
                    "lane": "models/lane.onnx",
                },
            ).read_bytes()

            self.assertEqual(first, second)
            payload = json.loads(first)
            self.assertEqual(list(payload["models"]), ["detector", "lane"])

            run_manifest = build_run_manifest(
                root,
                run_id="android-1",
                created_at="2026-09-26T00:00:00Z",
                adapter="android-a73",
                source="live-camera",
                artifacts={"models": "models_manifest.json"},
                experiment=self.experiment(),
                evidence=EvidenceMetadata(
                    evidence_domain="a73",
                    ground_truth_type="none",
                    claim_scope="quantitative",
                    model_hash=sha256_file(root / "models_manifest.json"),
                    calibration_hash=None,
                    protocol_version="1.0",
                ),
            )
            run_manifest_path = write_manifest(root / "manifest.json", run_manifest)
            self.assertEqual(validate_manifest_files(run_manifest_path), [])
            (root / "models/lane.onnx").unlink()
            self.assertEqual(
                validate_manifest_files(run_manifest_path),
                ["missing model file: models/lane.onnx"],
            )

    def test_models_manifest_cannot_overwrite_a_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "model.onnx"
            model.write_bytes(b"model")

            with self.assertRaisesRegex(ValueError, "must not overwrite"):
                write_models_manifest(
                    root,
                    "model.onnx",
                    {"detector": "model.onnx"},
                )
            self.assertEqual(model.read_bytes(), b"model")

            with self.assertRaisesRegex(ValueError, "must not overwrite"):
                write_models_manifest(
                    root,
                    "model.onnx",
                    {"detector": "./model.onnx"},
                )
            self.assertEqual(model.read_bytes(), b"model")

    def test_reserved_evidence_fields_reject_unsupported_protocol(self):
        manifest = RunManifest(
            run_id="legacy-check",
            created_at="2026-09-26T00:00:00Z",
            adapter="dummy",
            source="input",
            artifacts={"model": "model.onnx"},
            file_hashes={"model.onnx": "a" * 64},
            experiment=self.experiment(),
            metadata={
                "evidence": {
                    "evidence_domain": "kitti",
                    "ground_truth_type": "dataset",
                    "claim_scope": "quantitative",
                    "model_hash": "a" * 64,
                    "calibration_hash": None,
                    "protocol_version": "2.0",
                }
            },
        )

        with self.assertRaisesRegex(ValueError, "unsupported evidence protocol_version"):
            evidence_from_manifest(manifest)

    def test_binary_models_manifest_returns_validation_error(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / "models_manifest.json"
            bundle.write_bytes(b"\xff\xfe")
            manifest = build_run_manifest(
                root,
                run_id="binary-models",
                created_at="2026-09-26T00:00:00Z",
                adapter="dummy",
                source="input",
                artifacts={"models": bundle.name},
                experiment=self.experiment(),
            )
            path = write_manifest(root / "manifest.json", manifest)

            errors = validate_manifest_files(path)
            self.assertEqual(len(errors), 1)
            self.assertTrue(errors[0].startswith("invalid models manifest:"))


if __name__ == "__main__":
    unittest.main()
