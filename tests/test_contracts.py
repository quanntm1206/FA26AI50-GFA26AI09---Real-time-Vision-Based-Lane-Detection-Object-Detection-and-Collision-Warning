import json
import unittest

from adas_baselines.contracts import (
    BBox,
    DepthArtifact,
    Detection,
    ExperimentContext,
    FrameRecord,
    LaneEstimate,
    LanePoint,
    LanePolyline,
    RiskAssessment,
    RunManifest,
    Timing,
    ValidationError,
)


def experiment_context():
    return ExperimentContext(
        model_name="baseline",
        model_variant="tiny",
        paper_reference="Baseline implementation",
        git_revision="abc1234",
        seed=42,
        config_sha256="c" * 64,
        dataset="BDD100K",
        split="validation",
        split_manifest_sha256="d" * 64,
        image_width=1280,
        image_height=720,
        preprocessing={"resize": [1280, 720], "normalize": True},
        hardware="test-cpu",
        environment="python-3.10",
        dependency_snapshot="requirements.lock sha256:abc",
        started_at="2026-09-14T00:00:00Z",
        finished_at="2026-09-14T00:01:00Z",
    )


class ContractTests(unittest.TestCase):
    def test_frame_record_round_trip_preserves_json_nulls(self):
        record = FrameRecord(
            frame_id="000001",
            timestamp_seconds=0.04,
            lanes=LaneEstimate(
                left=(LanePoint(0.1, 0.9), LanePoint(0.2, 0.5)),
                right=(LanePoint(0.9, 0.9), LanePoint(0.8, 0.5)),
                confidence=0.8,
            ),
            detections=(Detection("car", 0.9, BBox(10, 20, 30, 40)),),
            depth=DepthArtifact("depth/000001.npy", "npy", 640, 384, "a" * 64),
            risk=RiskAssessment("warning", 0.75, None),
            timing=Timing(4.0, 8.0, 2.0),
        )

        payload = record.to_dict()
        self.assertIsNone(payload["risk"]["ttc_seconds"])
        self.assertEqual(FrameRecord.from_dict(json.loads(json.dumps(payload))), record)

    def test_lane_points_must_be_normalized(self):
        with self.assertRaises(ValidationError):
            LanePoint(1.01, 0.5)

    def test_lane_polylines_preserve_role_and_confidence(self):
        estimate = LaneEstimate(
            polylines=(
                LanePolyline("left", (LanePoint(0.2, 1.0), LanePoint(0.3, 0.5)), 0.7),
            )
        )

        self.assertEqual(LaneEstimate.from_dict(json.loads(json.dumps(estimate.to_dict()))), estimate)
        self.assertEqual(estimate.left, estimate.polylines[0].points)
        self.assertAlmostEqual(estimate.confidence, 0.7)
        with self.assertRaises(ValidationError):
            LanePolyline("unknown", (LanePoint(0.2, 1.0),), 0.7)

    def test_bbox_requires_valid_xyxy_coordinates(self):
        with self.assertRaises(ValidationError):
            BBox(10, 10, 10, 20)
        with self.assertRaises(ValidationError):
            BBox(-1, 0, 10, 20)

    def test_confidence_and_ttc_are_strictly_validated(self):
        with self.assertRaises(ValidationError):
            Detection("car", True, BBox(0, 0, 1, 1))
        with self.assertRaises(ValidationError):
            RiskAssessment("warning", 0.5, -0.1)

    def test_optional_detection_depth_risk_and_timing_fields_round_trip(self):
        record = FrameRecord(
            "1",
            0,
            detections=(Detection("car", 0.9, BBox(0, 0, 10, 10), class_id=2),),
            depth=DepthArtifact(
                "depth/1.npy", "npy", 10, 10, "a" * 64,
                scale_type="metric", valid_ratio=0.95, uncertainty=0.2,
            ),
            risk=RiskAssessment(
                "warning", 0.8, None, distance_m=12.5, relative_speed_mps=-2.0,
                in_ego_path=True, reason_codes=("closing", "in_path"),
            ),
            timing=Timing(1, 2, 3, fps=30, peak_vram_mb=512),
        )
        restored = FrameRecord.from_dict(json.loads(json.dumps(record.to_dict())))
        self.assertEqual(restored, record)
        self.assertIsNone(restored.risk.ttc_seconds)

    def test_new_optional_fields_are_strictly_validated(self):
        bbox = BBox(0, 0, 1, 1)
        invalid_factories = [
            lambda: Detection("car", 0.5, bbox, class_id=True),
            lambda: Detection("car", 0.5, bbox, class_id=-1),
            lambda: DepthArtifact("d.npy", "npy", 1, 1, "a" * 64, scale_type="absolute"),
            lambda: DepthArtifact("d.npy", "npy", 1, 1, "a" * 64, valid_ratio=1.1),
            lambda: DepthArtifact("d.npy", "npy", 1, 1, "a" * 64, uncertainty=-1),
            lambda: RiskAssessment("safe", 0, distance_m=0),
            lambda: RiskAssessment("safe", 0, relative_speed_mps=float("inf")),
            lambda: RiskAssessment("safe", 0, in_ego_path=1),
            lambda: RiskAssessment("safe", 0, reason_codes=("",)),
            lambda: Timing(fps=-1),
            lambda: Timing(peak_vram_mb=-1),
        ]
        for factory in invalid_factories:
            with self.subTest(factory=factory):
                with self.assertRaises(ValidationError):
                    factory()

    def test_legacy_optional_contract_constructors_remain_valid(self):
        detection = Detection("car", 0.5, BBox(0, 0, 1, 1), "track-1")
        depth = DepthArtifact("d.npy", "npy", 1, 1, "a" * 64)
        risk = RiskAssessment("safe", 0.1, None)
        timing = Timing(1, 2, 3)
        self.assertIsNone(detection.class_id)
        self.assertIsNone(depth.scale_type)
        self.assertEqual(risk.reason_codes, ())
        self.assertIsNone(timing.fps)

    def test_from_dict_rejects_unknown_or_missing_fields(self):
        with self.assertRaises(ValidationError):
            FrameRecord.from_dict({"frame_id": "1", "timestamp_seconds": 0, "extra": 1})

    def test_manifest_enforces_contract_version(self):
        manifest = RunManifest(
            run_id="run-1",
            created_at="2026-09-14T00:00:00Z",
            adapter="dummy",
            source="video.mp4",
            artifacts={"frames": "frames.jsonl"},
            file_hashes={"frames.jsonl": "b" * 64},
            experiment=experiment_context(),
        )
        self.assertEqual(manifest.contract_version, "1.0")
        with self.assertRaises(ValidationError):
            RunManifest.from_dict({**manifest.to_dict(), "contract_version": "2.0"})
        payload = manifest.to_dict()
        del payload["contract_version"]
        with self.assertRaises(ValidationError):
            RunManifest.from_dict(payload)

    def test_manifest_rejects_unsafe_paths_and_non_json_metadata(self):
        common = dict(
            run_id="run-1",
            created_at="2026-09-14T00:00:00Z",
            adapter="dummy",
            source="video.mp4",
            file_hashes={"frames.jsonl": "b" * 64},
            experiment=experiment_context(),
        )
        with self.assertRaises(ValidationError):
            RunManifest(artifacts={"frames": "../frames.jsonl"}, **common)
        with self.assertRaises(ValidationError):
            RunManifest(artifacts={"frames": "C:/temp/frames.jsonl"}, **common)
        with self.assertRaises(ValidationError):
            RunManifest(artifacts={"frames": "frames.jsonl"}, metadata={"bad": {1, 2}}, **common)
        for metadata in (
            {1: "non-string key"},
            {"tuple": (1, 2)},
            {"nested": [{"value": float("nan")}]},
        ):
            with self.subTest(metadata=metadata):
                with self.assertRaises(ValidationError):
                    RunManifest(artifacts={"frames": "frames.jsonl"}, metadata=metadata, **common)
        with self.assertRaises(ValidationError):
            RunManifest(
                artifacts={"frames": "frames.jsonl"},
                **{**common, "created_at": "not-a-timestamp"},
            )
        with self.assertRaises(ValidationError):
            RunManifest(
                artifacts={"frames": "frames.jsonl", "summary": "summary.json"},
                **common,
            )

    def test_nested_nulls_and_non_string_mapping_keys_raise_validation_error(self):
        base = {"frame_id": "1", "timestamp_seconds": 0}
        invalid_payloads = [
            {**base, "lanes": {"left": None}},
            {**base, "detections": None},
            {**base, "lanes": {1: []}},
        ]
        for payload in invalid_payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(ValidationError):
                    FrameRecord.from_dict(payload)

    def test_experiment_context_is_required_and_strict(self):
        manifest = RunManifest(
            run_id="run-1", created_at="2026-09-14T00:00:00Z", adapter="dummy",
            source="video.mp4", artifacts={"frames": "frames.jsonl"},
            file_hashes={"frames.jsonl": "b" * 64}, experiment=experiment_context(),
        )
        self.assertEqual(RunManifest.from_dict(json.loads(json.dumps(manifest.to_dict()))), manifest)
        missing = manifest.to_dict()
        del missing["experiment"]
        with self.assertRaises(ValidationError):
            RunManifest.from_dict(missing)
        with self.assertRaises(ValidationError):
            ExperimentContext.from_dict({**experiment_context().to_dict(), "seed": True})
        with self.assertRaises(ValidationError):
            ExperimentContext.from_dict({**experiment_context().to_dict(), "finished_at": "2020-01-01T00:00:00Z"})

    def test_manifest_accepts_explicit_experiment_fields_and_normalizes_nested(self):
        context_payload = experiment_context().to_dict()
        payload = {
            "contract_version": "1.0",
            "run_id": "run-1", "created_at": "2026-09-14T00:00:00Z", "adapter": "dummy",
            "source": "video.mp4", "artifacts": {"frames": "frames.jsonl"},
            "file_hashes": {"frames.jsonl": "b" * 64},
            **context_payload,
        }
        manifest = RunManifest.from_dict(payload)
        self.assertEqual(manifest.experiment, experiment_context())
        self.assertIn("experiment", manifest.to_dict())


if __name__ == "__main__":
    unittest.main()
