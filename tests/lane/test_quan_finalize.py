from pathlib import Path

import pytest

from adas_baselines.lane.quan_finalize import (
    checkpoint_epoch,
    checkpoint_selection_payload,
    laneatt_native_image_size,
    split_image_records,
    write_image_only_split,
)


def test_split_manifest_is_sanitized_to_image_paths(tmp_path: Path) -> None:
    source = tmp_path / "val.txt"
    source.write_text(
        "/a/0001.jpg /a/0001.png 1 0 0 0\n/b/0002.jpg\n",
        encoding="utf-8",
    )
    output = tmp_path / "val_images.txt"

    count = write_image_only_split(source, output)

    assert count == 2
    assert split_image_records(output) == ["/a/0001.jpg", "/b/0002.jpg"]


@pytest.mark.parametrize(
    ("name", "model", "expected"),
    (
        ("ep049.pth", "ufld", 49),
        ("model_0015.pt", "laneatt", 15),
        ("14.pth", "clrnet", 15),
    ),
)
def test_checkpoint_epoch_uses_upstream_names(name: str, model: str, expected: int) -> None:
    assert checkpoint_epoch(name, model) == expected


def test_selection_record_requires_full_validation_coverage(tmp_path: Path) -> None:
    checkpoint = tmp_path / "ep049.pth"
    config = tmp_path / "culane.py"
    split = tmp_path / "val.txt"
    evaluator = tmp_path / "evaluate"
    for path in (checkpoint, config, split, evaluator):
        path.write_bytes(path.name.encode("ascii"))

    with pytest.raises(RuntimeError, match="coverage mismatch"):
        checkpoint_selection_payload(
            model="ufld",
            run_id="ufld_screen_seed17",
            seed=17,
            checkpoint=checkpoint,
            config=config,
            split_list=split,
            evaluator=evaluator,
            prediction_files=9,
            expected_predictions=10,
            validation_metrics={},
            command=["python", "freeze.py"],
            code_revision="a" * 40,
        )


def test_selection_record_never_uses_test_for_selection(tmp_path: Path) -> None:
    checkpoint = tmp_path / "model_0015.pt"
    config = tmp_path / "config.yaml"
    split = tmp_path / "val.txt"
    evaluator = tmp_path / "evaluate"
    for path in (checkpoint, config, split, evaluator):
        path.write_bytes(path.name.encode("ascii"))

    payload = checkpoint_selection_payload(
        model="laneatt",
        run_id="laneatt_screen_seed17",
        seed=17,
        checkpoint=checkpoint,
        config=config,
        split_list=split,
        evaluator=evaluator,
        prediction_files=10,
        expected_predictions=10,
        validation_metrics={"f_measure": 0.75},
        command=["python", "freeze.py"],
        code_revision="a" * 40,
    )

    assert payload["status"] == "FROZEN"
    assert payload["selection_split"] == "validation"
    assert payload["test_used_for_selection"] is False
    assert payload["checkpoint_epoch"] == 15


def test_laneatt_validation_uses_model_native_anchor_resolution() -> None:
    config = {
        "model": {"parameters": {"img_h": 360, "img_w": 640}},
        "datasets": {"val": {"parameters": {"img_size": [288, 512]}}},
    }

    assert laneatt_native_image_size(config) == [360, 640]
