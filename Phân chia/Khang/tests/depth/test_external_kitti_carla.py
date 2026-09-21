import json
from pathlib import Path
import tempfile
import unittest

from adas_baselines.depth.carla import CarlaFrame, build_carla_frame_record, build_carla_oracle_metadata
from adas_baselines.depth.external import ExternalDepthAdapter, ExternalDepthSpec, load_depth_spec
from adas_baselines.depth.kitti import discover_kitti_selection


class ExternalDepthTests(unittest.TestCase):
    def test_external_spec_requires_existing_repo_without_downloading(self) -> None:
        spec = ExternalDepthSpec(
            name="metric3d",
            repository_url="https://github.com/YvanYin/Metric3D",
            paper_url="https://doi.org/10.1109/ICCV51070.2023.00830",
            revision="PIN_BEFORE_TRAINING",
            checkpoint="checkpoints/model.pth",
        )

        with self.assertRaisesRegex(FileNotFoundError, "not available locally"):
            spec.validate_local(Path("missing-repository"))

    def test_json_compatible_config_loads_without_yaml_dependency(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "depth.yaml"
            path.write_text(
                json.dumps(
                    {
                        "name": "unidepth",
                        "repository_url": "https://github.com/lpiccinelli-eth/UniDepth",
                        "paper_url": "https://doi.org/10.1109/CVPR52733.2024.00963",
                        "revision": "PIN_BEFORE_TRAINING",
                        "checkpoint": "checkpoints/model.pth",
                        "scale_type": "metric",
                        "units": "m",
                        "auto_download": False,
                        "command": ["python", "infer.py", "--input", "{input}", "--output", "{output}"],
                    }
                ),
                encoding="utf-8",
            )

            spec = load_depth_spec(path)

        self.assertEqual(spec.name, "unidepth")
        self.assertEqual(spec.units, "m")

    def test_external_adapter_builds_explicit_local_command(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            repository = Path(directory)
            checkpoint = repository / "checkpoints" / "model.pth"
            checkpoint.parent.mkdir()
            checkpoint.write_bytes(b"weights")
            spec = ExternalDepthSpec(
                name="depth-model",
                repository_url="https://example.test/repo",
                paper_url="https://example.test/paper",
                revision="abc123",
                checkpoint="checkpoints/model.pth",
                command=("python", "infer.py", "--checkpoint", "{checkpoint}", "--input", "{input}", "--output", "{output}"),
            )

            adapter = ExternalDepthAdapter(spec, repository)
            command = adapter.build_command(input_path="input.png", output_path="prediction.npz")

        self.assertEqual(command[0:2], ["python", "infer.py"])
        self.assertIn(str(checkpoint.resolve()), command)
        self.assertTrue(command[-1].endswith("prediction.npz"))


class KittiDiscoveryTests(unittest.TestCase):
    def test_pairs_selected_rgb_and_ground_truth_by_relative_stem(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / "val_selection_cropped" / "image" / "2011_01.png"
            depth = root / "val_selection_cropped" / "groundtruth_depth" / "2011_01.png"
            image.parent.mkdir(parents=True)
            depth.parent.mkdir(parents=True)
            image.write_bytes(b"rgb")
            depth.write_bytes(b"depth")

            samples = discover_kitti_selection(root)

        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0].sample_id, "2011_01")
        self.assertTrue(samples[0].image_path.endswith("2011_01.png"))

    def test_pairs_legacy_selection_filename_suffixes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prefix = "scene_0000000005"
            image = root / "val_selection_cropped" / "image" / f"{prefix}_image_02.png"
            depth = root / "val_selection_cropped" / "groundtruth_depth" / f"{prefix}_groundtruth_depth_02.png"
            image.parent.mkdir(parents=True)
            depth.parent.mkdir(parents=True)
            image.write_bytes(b"rgb")
            depth.write_bytes(b"depth")

            samples = discover_kitti_selection(root)

        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0].sample_id, f"{prefix}_02")

    def test_pairs_actual_kitti_depth_selection_names(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_name = "2011_09_26_drive_0002_sync_image_0000000005_image_02.png"
            depth_name = "2011_09_26_drive_0002_sync_groundtruth_depth_0000000005_image_02.png"
            image = root / "val_selection_cropped" / "image" / image_name
            depth = root / "val_selection_cropped" / "groundtruth_depth" / depth_name
            image.parent.mkdir(parents=True)
            depth.parent.mkdir(parents=True)
            image.write_bytes(b"rgb")
            depth.write_bytes(b"depth")

            samples = discover_kitti_selection(root)

        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0].sample_id, "2011_09_26_drive_0002_sync_0000000005_02")

    def test_rejects_unmatched_selection_samples(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / "val_selection_cropped" / "image" / "orphan.png"
            depth = root / "val_selection_cropped" / "groundtruth_depth" / "paired.png"
            image.parent.mkdir(parents=True)
            depth.parent.mkdir(parents=True)
            image.write_bytes(b"rgb")
            depth.write_bytes(b"depth")

            with self.assertRaisesRegex(ValueError, "unmatched KITTI samples"):
                discover_kitti_selection(root)


class CarlaContractTests(unittest.TestCase):
    def test_carla_record_keeps_ground_truth_in_metadata_not_model_input(self) -> None:
        frame = CarlaFrame(
            frame_id="42",
            timestamp_seconds=1.5,
            rgb_path="rgb/000042.png",
            depth_path="depth/000042.npz",
            collision=False,
            ego_speed_mps=10.0,
            objects=({"actor_id": 7, "distance_m": 18.0, "speed_mps": 4.0},),
            camera_calibration={"width": 1280, "height": 720, "fov_degrees": 90.0},
            scenario_metadata={"scenario_id": "closing-vehicle", "seed": 42, "town": "Town04"},
            ego_transform={"x_m": 1.0, "y_m": 2.0, "yaw_degrees": 0.0},
        )

        record = build_carla_frame_record(frame)
        payload = record.to_dict()
        json.dumps(payload, allow_nan=False)

        self.assertEqual(payload["frame_id"], "42")
        self.assertIsNone(payload["depth"])
        self.assertEqual(frame.objects[0]["distance_m"], 18.0)
        oracle = build_carla_oracle_metadata(frame)
        self.assertEqual(oracle["camera_calibration"]["width"], 1280)
        self.assertEqual(oracle["scenario_metadata"]["seed"], 42)
        self.assertEqual(oracle["ego_transform"]["x_m"], 1.0)

    def test_carla_frame_rejects_boolean_numeric_fields(self) -> None:
        common = dict(
            frame_id="1", rgb_path="rgb/1.png", depth_path="depth/1.npz",
            collision=False, objects=(),
        )
        with self.assertRaisesRegex(ValueError, "timestamp_seconds"):
            CarlaFrame(timestamp_seconds=True, ego_speed_mps=1.0, **common)
        with self.assertRaisesRegex(ValueError, "ego_speed_mps"):
            CarlaFrame(timestamp_seconds=0.0, ego_speed_mps=True, **common)


if __name__ == "__main__":
    unittest.main()
