import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from adas_baselines.lane.external import (
    ExternalLaneAdapter,
    ExternalLaneConfig,
    ExternalLaneConfigError,
    load_external_lane_config,
)


ROOT = Path(__file__).resolve().parents[2]


class ExternalLaneAdapterTests(unittest.TestCase):
    def test_all_external_configs_have_required_provenance_and_contract(self):
        for name in ("ufld", "laneatt", "resa", "clrnet"):
            path = ROOT / "configs" / "lane" / f"{name}.yaml"
            payload = json.loads(path.read_text(encoding="utf-8"))
            config = load_external_lane_config(path)
            self.assertEqual(config.name, name)
            self.assertTrue(payload["paper_url"].startswith("https://"))
            self.assertTrue(payload["official_repo_url"].startswith("https://github.com/"))
            self.assertIn(payload["revision"]["status"], {"pinned", "placeholder"})
            self.assertEqual(payload["expected_output"]["format"], "culane_lines")
            self.assertEqual(payload["readiness"]["status"], "blocked")
            self.assertEqual(config.readiness_status, "blocked")

    def test_validation_reports_missing_repo_checkpoint_and_command(self):
        config = ExternalLaneConfig(
            name="ufld",
            paper_url="https://example.test/paper",
            official_repo_url="https://github.com/example/repo",
            revision="TODO_PIN_COMMIT",
            revision_status="placeholder",
            repository_path=Path("missing-repo"),
            checkpoint_path=Path("missing.ckpt"),
            command=(),
            expected_output={"format": "culane_lines", "path": "predictions"},
        )
        issues = ExternalLaneAdapter(config).validate_setup()
        self.assertEqual(
            {issue.field for issue in issues},
            {"revision", "repository_path", "checkpoint_path", "command"},
        )

    def test_valid_setup_expands_command_without_running_it(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            repo.mkdir()
            checkpoint = root / "model.pth"
            checkpoint.write_bytes(b"weights")
            config = ExternalLaneConfig(
                name="ufld",
                paper_url="https://example.test/paper",
                official_repo_url="https://github.com/example/repo",
                revision="abc123",
                revision_status="pinned",
                repository_path=repo,
                checkpoint_path=checkpoint,
                command=("python", "test.py", "--checkpoint", "{checkpoint}", "--input", "{input}", "--output", "{output}"),
                expected_output={"format": "culane_lines", "path": "predictions"},
            )
            adapter = ExternalLaneAdapter(config)

            with adapter:
                command = adapter.build_command(input_path=root / "images", output_path=root / "out")

            self.assertEqual(command[0:2], ["python", "test.py"])
            self.assertIn(str(checkpoint.resolve()), command)
            self.assertEqual(adapter.validate_setup(), ())

    def test_build_command_requires_loaded_lifecycle(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            repo.mkdir()
            checkpoint = root / "model.pth"
            checkpoint.touch()
            adapter = ExternalLaneAdapter(
                ExternalLaneConfig(
                    name="ufld",
                    paper_url="https://example.test/paper",
                    official_repo_url="https://github.com/example/repo",
                    revision="abc123",
                    revision_status="pinned",
                    repository_path=repo,
                    checkpoint_path=checkpoint,
                    command=("python", "test.py", "{checkpoint}", "{input}", "{output}"),
                    expected_output={"format": "culane_lines", "path": "predictions"},
                )
            )
            with self.assertRaisesRegex(RuntimeError, "loaded"):
                adapter.build_command(input_path=root / "in", output_path=root / "out")

    def test_local_validation_rejects_remote_command_tokens(self):
        config = ExternalLaneConfig(
            name="ufld",
            paper_url="https://example.test/paper",
            official_repo_url="https://github.com/example/repo",
            revision="abc123",
            revision_status="pinned",
            repository_path=Path.cwd(),
            checkpoint_path=Path(__file__),
            command=("https://example.test/runner", "{checkpoint}", "{input}", "{output}"),
            expected_output={"format": "culane_lines", "path": "predictions"},
        )
        issues = ExternalLaneAdapter(config).validate_local()
        self.assertIn("command", {issue.field for issue in issues})

    def test_local_validation_requires_batch_path_placeholders(self):
        config = ExternalLaneConfig(
            name="ufld",
            paper_url="https://example.test/paper",
            official_repo_url="https://github.com/example/repo",
            revision="abc123",
            revision_status="pinned",
            repository_path=Path.cwd(),
            checkpoint_path=Path(__file__),
            command=("python", "test.py"),
            expected_output={"format": "culane_lines", "path": "predictions"},
        )
        issues = ExternalLaneAdapter(config).validate_local()
        command_issue = next(issue for issue in issues if issue.field == "command")
        self.assertIn("{checkpoint}", command_issue.message)
        self.assertIn("{input}", command_issue.message)
        self.assertIn("{output}", command_issue.message)

    def test_shipped_configs_are_explicitly_not_ready(self):
        for name in ("ufld", "laneatt", "resa", "clrnet"):
            config = load_external_lane_config(ROOT / "configs" / "lane" / f"{name}.yaml")
            issues = ExternalLaneAdapter(config).validate_local()
            self.assertEqual(
                {issue.field for issue in issues},
                {"revision", "repository_path", "checkpoint_path", "command"},
            )

    def test_load_rejects_unknown_config_keys(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.yaml"
            path.write_text('{"name":"x","unexpected":true}', encoding="utf-8")
            with self.assertRaises(ExternalLaneConfigError):
                load_external_lane_config(path)


if __name__ == "__main__":
    unittest.main()
