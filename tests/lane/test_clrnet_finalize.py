import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import finalize_clrnet_culane

from adas_baselines.lane.clrnet_finalize import (
    benchmark_scope_for_gpu,
    ensure_clrnet_predictions,
    export_clrnet_finalization_artifacts,
    resolve_clrnet_run_artifacts,
    strip_data_parallel_prefix,
)


class CLRNetFinalizationTests(unittest.TestCase):
    def test_isolated_finalize_cli_requires_portable_roots(self):
        parser = finalize_clrnet_culane.build_parser()
        args = parser.parse_args(
            [
                "--project-root", "project",
                "--data-root", "data",
                "--artifact-root", "artifacts",
            ]
        )

        self.assertEqual(args.run_id, "clrnet_screen_seed17")
        self.assertEqual(args.benchmark_frames, 200)
        self.assertEqual(args.warmup_iterations, 20)

    def test_rtx_5060_ti_is_the_locked_final_runtime_target(self):
        self.assertEqual(
            benchmark_scope_for_gpu("NVIDIA GeForce RTX 5060 Ti"),
            "final_rtx5060_ti",
        )
        self.assertEqual(
            benchmark_scope_for_gpu("NVIDIA GeForce RTX 4090"),
            "development_non_final_hardware",
        )

    def test_missing_final_predictions_use_test_loader_not_validation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / "project"
            repo = project / "external" / "lane" / "clrnet"
            repo.mkdir(parents=True)
            culane = root / "CULane"
            work_dir = root / "work"
            checkpoint = work_dir / "ckpt" / "14.pth"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"checkpoint")
            config = work_dir / "config.py"
            config.write_text("backbone = {'pretrained': True}\ndataset = {'train': {}, 'val': {}, 'test': {}}\n", encoding="utf-8")
            training_log = root / "train.log"
            training_log.write_text("done\n", encoding="utf-8")
            artifacts = type("Artifacts", (), {
                "predictions": work_dir,
                "finalization_dir": root / "finalization",
                "config": config,
                "checkpoint": checkpoint,
            })()

            generated = artifacts.finalization_dir / "prediction_generation" / "run"

            def fake_run(command, **kwargs):
                self.assertIn("--test", command)
                self.assertNotIn("--validate", command)
                generated.mkdir(parents=True)
                (generated / "sample.lines.txt").write_text("", encoding="utf-8")
                return type("Completed", (), {"returncode": 0})()

            with patch("adas_baselines.lane.clrnet_finalize.subprocess.run", side_effect=fake_run):
                prediction_root = ensure_clrnet_predictions(
                    project_root=project,
                    culane_root=culane,
                    artifacts=artifacts,
                    expected_count=1,
                )

            self.assertEqual(prediction_root, generated)

    def test_shared_freeze_and_final_test_clis_accept_clrnet(self):
        from scripts import finalize_quan_lane_culane, freeze_quan_lane_checkpoint

        freeze = freeze_quan_lane_checkpoint.build_parser().parse_args([
            "--model", "clrnet", "--project-root", "project", "--data-root", "data",
            "--artifact-root", "artifacts", "--run-id", "run", "--checkpoint", "14.pth",
            "--config", "config.py",
        ])
        final = finalize_quan_lane_culane.build_parser().parse_args([
            "--model", "clrnet", "--project-root", "project", "--data-root", "data",
            "--artifact-root", "artifacts", "--run-id", "run", "--checkpoint", "14.pth",
            "--config", "config.py",
        ])

        self.assertEqual(freeze.model, "clrnet")
        self.assertEqual(final.model, "clrnet")

    def test_resolver_accepts_explicit_portable_artifact_root(self):
        with TemporaryDirectory() as tmp:
            artifact_root = Path(tmp) / "portable-results"
            run_root = artifact_root / "experiments" / "clrnet_screen_seed17"
            work_dir = run_root / "output" / "run"
            checkpoint = work_dir / "ckpt" / "14.pth"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"checkpoint")
            (work_dir / "config.py").write_text("epochs = 15\n", encoding="utf-8")
            (run_root / "output" / "train.log").write_text("complete\n", encoding="utf-8")

            artifacts = resolve_clrnet_run_artifacts(
                Path(tmp) / "unrelated-bundle",
                "clrnet_screen_seed17",
                completed_epochs=15,
                artifact_root=artifact_root,
            )

        self.assertEqual(artifacts.run_root, run_root)

    def test_resolver_selects_final_epoch_checkpoint_and_its_work_directory(self):
        with TemporaryDirectory() as tmp:
            bundle = Path(tmp)
            run_root = bundle / "artifacts" / "experiments" / "clrnet_screen_seed17"
            work_dir = run_root / "output" / "20260916_120000_lr_6e-04_b_24"
            checkpoint = work_dir / "ckpt" / "14.pth"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"checkpoint")
            (work_dir / "config.py").write_text("epochs = 15\n", encoding="utf-8")
            (run_root / "output" / "train.log").write_text("training completed\n", encoding="utf-8")

            artifacts = resolve_clrnet_run_artifacts(bundle, "clrnet_screen_seed17", completed_epochs=15)

        self.assertEqual(artifacts.checkpoint, checkpoint)
        self.assertEqual(artifacts.work_dir, work_dir)
        self.assertEqual(artifacts.config, work_dir / "config.py")
        self.assertEqual(artifacts.predictions, work_dir)

    def test_resolver_rejects_incomplete_training(self):
        with TemporaryDirectory() as tmp:
            bundle = Path(tmp)
            run_root = bundle / "artifacts" / "experiments" / "clrnet_screen_seed17"
            work_dir = run_root / "output" / "run"
            checkpoint = work_dir / "ckpt" / "13.pth"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"checkpoint")
            (work_dir / "config.py").write_text("epochs = 15\n", encoding="utf-8")
            (run_root / "output" / "train.log").write_text("partial\n", encoding="utf-8")

            with self.assertRaisesRegex(FileNotFoundError, "14.pth"):
                resolve_clrnet_run_artifacts(bundle, "clrnet_screen_seed17", completed_epochs=15)

    def test_strip_data_parallel_prefix_preserves_unprefixed_keys(self):
        state = {"module.backbone.weight": 1, "heads.bias": 2}

        stripped = strip_data_parallel_prefix(state)

        self.assertEqual(stripped, {"backbone.weight": 1, "heads.bias": 2})

    def test_export_writes_clrnet_json_and_csv(self):
        report = {
            "run_id": "clrnet_screen_seed17",
            "official_culane": {
                "aggregate": {"precision": 0.8, "recall": 0.75, "f_measure": 0.774},
                "scenarios": {
                    "normal": {"precision": 0.9, "recall": 0.8, "f_measure": 0.847, "false_positives": 2}
                },
            },
            "runtime": {"fps": 90.0, "total_ms": {"p95": 15.0}, "peak_vram_allocated_mb": 1200.0},
        }
        with TemporaryDirectory() as tmp:
            paths = export_clrnet_finalization_artifacts(report, Path(tmp))
            payload = json.loads(paths["json"].read_text(encoding="utf-8"))
            csv_text = paths["csv"].read_text(encoding="utf-8")

        self.assertEqual(payload["run_id"], "clrnet_screen_seed17")
        self.assertIn("aggregate", csv_text)
        self.assertIn("runtime", csv_text)

    def test_dedicated_notebook_has_separate_training_and_finalization_cells(self):
        notebook_path = Path(__file__).resolve().parents[2] / "Phân chia" / "Quân" / "notebooks" / "RUN_CLRNET_TRAINING.ipynb"
        notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
        sources = ["".join(cell.get("source", [])) for cell in notebook["cells"]]

        self.assertEqual(sum("CLRNET_TRAINING_CELL_V1" in source for source in sources), 1)
        self.assertEqual(sum("CLRNET_FINALIZE_CELL_V1" in source for source in sources), 1)
        self.assertTrue(any('RUN_ID = "clrnet_screen_seed17"' in source for source in sources))
        self.assertTrue(any("CLRNetProgressParser" in source for source in sources))
        self.assertTrue(any("finalize_quan_lane_culane.py" in source for source in sources))

    def test_clrnet_training_is_wsl_memory_safe_and_refreshes_paths(self):
        root = Path(__file__).resolve().parents[2]
        notebook = json.loads((root / "Phân chia" / "Quân" / "notebooks" / "RUN_CLRNET_TRAINING.ipynb").read_text(encoding="utf-8"))
        source = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
        launcher = (root / "scripts" / "train_official_lane.sh").read_text(encoding="utf-8")

        self.assertIn("resolve_lane_project_root", source)
        self.assertIn("PROJECT_ROOT = resolve_lane_project_root", source)
        self.assertIn('"MALLOC_ARENA_MAX": "2"', source)
        self.assertIn("workers = 0", launcher)
        self.assertIn("batch_size = 16", launcher)
        self.assertIn("dataset['val']['split'] = 'val'", launcher)
        self.assertIn("skip_train_validation = True", launcher)
        self.assertIn("resume_request_", launcher)

        runner = (root / "external" / "lane" / "clrnet" / "clrnet" / "engine" / "runner.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("not getattr(self.cfg, 'skip_train_validation', False)", runner)


if __name__ == "__main__":
    unittest.main()
