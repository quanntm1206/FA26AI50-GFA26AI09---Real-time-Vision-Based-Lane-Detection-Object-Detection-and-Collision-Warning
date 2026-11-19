import importlib.util
import json
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "train_resa_culane.py"


def _module():
    spec = importlib.util.spec_from_file_location("train_resa_culane", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _StateTarget:
    def __init__(self) -> None:
        self.loaded = None

    def load_state_dict(self, state) -> None:
        self.loaded = state


class _Recorder(_StateTarget):
    step = 0
    epoch = 0

    def load_state_dict(self, state) -> None:
        super().load_state_dict(state)
        self.step = state["step"]


class _Runner:
    def __init__(self) -> None:
        self.net = _StateTarget()
        self.optimizer = _StateTarget()
        self.scheduler = _StateTarget()
        self.recorder = _Recorder()
        self.warmup_scheduler = type("Warmup", (), {"last_step": -1})()


def test_resume_restores_all_upstream_checkpoint_state() -> None:
    module = _module()
    runner = _Runner()
    checkpoint = {
        "net": {"weight": 1},
        "optim": {"momentum": 2},
        "scheduler": {"last_epoch": 3},
        "recorder": {"step": 4_321},
        "epoch": 6,
    }

    start_epoch = module.restore_checkpoint_state(runner, checkpoint)

    assert runner.net.loaded == checkpoint["net"]
    assert runner.optimizer.loaded == checkpoint["optim"]
    assert runner.scheduler.loaded == checkpoint["scheduler"]
    assert runner.recorder.loaded == checkpoint["recorder"]
    assert runner.recorder.epoch == 6
    assert runner.warmup_scheduler.last_step == 4_321
    assert start_epoch == 7


def test_run_config_freezes_resa_r50_protocol_without_editing_upstream(tmp_path: Path) -> None:
    module = _module()
    source = tmp_path / "culane.py"
    source.write_text("epochs = 99\nbatch_size = 99\nimg_width = 1\nimg_height = 1\n", encoding="utf-8")
    target = tmp_path / "run" / "resa_culane.py"

    module.write_run_config(source=source, target=target, culane_root=Path("/data/CULane"), workers=0)
    text = target.read_text(encoding="utf-8")

    assert "epochs = 12" in text
    assert "batch_size = 8" in text
    assert "img_width = 800" in text
    assert "img_height = 288" in text
    assert "dataset['val']['data_list'] = 'val.txt'" in text
    assert "save_ep = 1" in text


def test_resa_summary_refuses_to_complete_without_measured_artifacts(tmp_path: Path) -> None:
    module = _module()
    (tmp_path / "training_receipt.json").write_text(
        json.dumps({"coverage": {"train": 88_880}, "artifact_hashes": {"config": "abc"}}), encoding="utf-8"
    )

    summary = module.build_summary(run_root=tmp_path)

    assert summary["schema_version"] == "lane-baseline-summary-v1"
    assert summary["status"] == "incomplete"
    assert "runtime" in summary["missing"]
    assert "test_metrics" in summary["missing"]


def test_training_loop_does_not_invoke_upstream_hardcoded_test_evaluator() -> None:
    source = SCRIPT.read_text(encoding="utf-8")

    assert "runner.validate(val_loader)" not in source
    assert "build_dataloader(cfg.dataset.val, cfg, is_train=False)" not in source


def test_resa_evaluator_list_uses_only_image_paths(tmp_path: Path) -> None:
    module = _module()
    source = tmp_path / "val.txt"
    target = tmp_path / "protocol" / "val_images.txt"
    source.write_text("/driver/a.jpg /laneseg/a.png 1 1 0 0\n/driver/b.jpg /laneseg/b.png 1 0 0 0\n", encoding="utf-8")

    count = module.write_evaluator_list(source, target)

    assert count == 2
    assert target.read_text(encoding="utf-8").splitlines() == ["/driver/a.jpg", "/driver/b.jpg"]


def test_checkpoint_inference_does_not_download_pretrained_backbone() -> None:
    source = SCRIPT.read_text(encoding="utf-8")

    disable = source.index("cfg.backbone.pretrained = False")
    build = source.index("net = build_net(cfg)", disable)
    assert disable < build


def test_stages_official_evaluator_for_upstream_resa_check_idempotently(tmp_path: Path) -> None:
    module = _module()
    source = tmp_path / "official" / "evaluate"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"official evaluator")
    repo = tmp_path / "resa"

    first = module.stage_upstream_evaluator(source=source, repo_root=repo)
    second = module.stage_upstream_evaluator(source=source, repo_root=repo)
    target = repo / "runner" / "evaluator" / "culane" / "lane_evaluation" / "evaluate"

    assert target.read_bytes() == source.read_bytes()
    assert first == second
    assert first["sha256"] == module._sha256(source)


def test_resa_official_evaluator_preserves_directory_separators(tmp_path: Path) -> None:
    module = _module()
    evaluator = tmp_path / "evaluate"
    evaluator.write_bytes(b"binary")
    output = tmp_path / "normal.txt"

    def fake_run(command, **_kwargs):
        for flag in ("-a", "-d", "-i"):
            assert command[command.index(flag) + 1].endswith("/")
        output.write_text(
            "tp: 1 fp: 2 fn: 3\nprecision: 0.333333\nrecall: 0.25\nFmeasure: 0.285714\n",
            encoding="utf-8",
        )

    with patch.object(module.subprocess, "run", side_effect=fake_run):
        result = module._official_eval(
            evaluator=evaluator,
            culane_root=tmp_path / "CULane",
            prediction_root=tmp_path / "predictions",
            list_path=tmp_path / "scenario.txt",
            output_path=output,
            scenario_name="normal",
        )

    assert result["f_measure"] == 0.285714


def test_repair_test_evaluation_reuses_predictions_without_overwriting_original(tmp_path: Path) -> None:
    module = _module()
    run_root = tmp_path / "run"
    culane_root = tmp_path / "CULane"
    checkpoint = tmp_path / "11.pth"
    evaluator = tmp_path / "evaluate"
    checkpoint.write_bytes(b"checkpoint")
    evaluator.write_bytes(b"binary")
    (run_root / "final_test" / "predictions").mkdir(parents=True)
    (run_root / "protocol").mkdir(parents=True)
    (run_root / "protocol" / "test_images.txt").write_text("/driver/a.jpg\n", encoding="utf-8")
    for relative in module.CULANE_OFFICIAL_TEST_SPLITS.values():
        path = culane_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("driver/a.jpg\n", encoding="utf-8")
    original = {
        "schema_version": "resa-evaluation-v1",
        "split": "test",
        "coverage": {"test": 34_680},
        "checkpoint": str(checkpoint),
        "metrics": {"aggregate": {"f_measure": 0.75}, "scenarios": {}},
        "artifact_hashes": {"checkpoint_sha256": module._sha256(checkpoint)},
    }
    original_path = run_root / "final_test.json"
    original_path.write_text(json.dumps(original), encoding="utf-8")
    original_bytes = original_path.read_bytes()

    calls = []

    def fake_eval(**kwargs):
        calls.append(kwargs)
        return {
            "precision": 0.8,
            "recall": 0.7,
            "f_measure": 0.75,
            "true_positives": 10,
            "false_positives": 2,
            "false_negatives": 3,
        }

    with patch.object(module, "_official_eval", side_effect=fake_eval):
        repaired = module.repair_test_evaluation(
            culane_root=culane_root,
            run_root=run_root,
            evaluator=evaluator,
            checkpoint_path=checkpoint,
        )

    assert original_path.read_bytes() == original_bytes
    assert repaired["supersedes"] == "final_test.json"
    assert repaired["repair"]["reused_predictions"] is True
    assert len(calls) == 10
    assert (run_root / "final_test_repaired.json").is_file()


def test_resa_summary_prefers_repaired_final_evaluation(tmp_path: Path) -> None:
    module = _module()
    original = {
        "coverage": {"test": 34_680},
        "metrics": {"aggregate": {"f_measure": 0.1}, "scenarios": {}},
        "artifact_hashes": {"test_list_sha256": "a" * 64},
    }
    repaired = {
        **original,
        "metrics": {"aggregate": {"f_measure": 0.2}, "scenarios": {}},
        "supersedes": "final_test.json",
    }
    (tmp_path / "final_test.json").write_text(json.dumps(original), encoding="utf-8")
    (tmp_path / "final_test_repaired.json").write_text(json.dumps(repaired), encoding="utf-8")

    summary = module.build_summary(run_root=tmp_path)

    assert summary["metrics"]["test"]["aggregate"]["f_measure"] == 0.2
    assert summary["evaluator"]["raw_output"].endswith("final_test_repaired.json")
