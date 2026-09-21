import json
from pathlib import Path

import pytest

from scripts.cvat_lane_legal_sync import _parser, build_create_plan, create_tasks


def _package_root(tmp_path: Path) -> Path:
    root = tmp_path / "cvat"
    (root / "public").mkdir(parents=True)
    (root / "sealed_test").mkdir()
    (root / "public" / "train_primary.zip").write_bytes(b"zip")
    (root / "sealed_test" / "test_primary.zip").write_bytes(b"zip")
    (root / "cvat_labels.json").write_text(
        json.dumps([{"name": "lane_marking", "type": "polyline", "attributes": []}]), encoding="utf-8"
    )
    (root / "task_index.json").write_text(
        json.dumps(
            {
                "label_schema": "cvat_labels.json",
                "tasks": {
                    "train_primary": {
                        "count": 5,
                        "package": "public/train_primary.zip",
                        "role": "primary_annotation",
                    },
                    "test_primary": {
                        "count": 2,
                        "package": "sealed_test/test_primary.zip",
                        "role": "primary_annotation",
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    return root


def test_create_plan_excludes_sealed_test_by_default(tmp_path: Path) -> None:
    plan = build_create_plan(_package_root(tmp_path), name_prefix="Vietnam Lane Legal")

    assert [item["task_key"] for item in plan["tasks"]] == ["train_primary"]
    assert plan["excluded_sealed_tasks"] == ["test_primary"]
    assert plan["labels"][0]["name"] == "lane_marking"


def test_create_plan_requires_explicit_flag_for_sealed_test(tmp_path: Path) -> None:
    plan = build_create_plan(_package_root(tmp_path), name_prefix="Lane", include_sealed_test=True)

    assert [item["task_key"] for item in plan["tasks"]] == ["test_primary", "train_primary"]
    assert plan["excluded_sealed_tasks"] == []


def test_dry_run_does_not_require_credentials_or_sdk(tmp_path: Path) -> None:
    report = create_tasks(
        _package_root(tmp_path),
        host="http://127.0.0.1:8080",
        name_prefix="Lane",
        execute=False,
        include_sealed_test=False,
        access_token=None,
    )

    assert report["executed"] is False
    assert report["created_tasks"] == []
    assert report["plan"]["tasks"][0]["task_key"] == "train_primary"


def test_execute_requires_access_token(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="CVAT_ACCESS_TOKEN"):
        create_tasks(
            _package_root(tmp_path),
            host="http://127.0.0.1:8080",
            name_prefix="Lane",
            execute=True,
            include_sealed_test=False,
            access_token=None,
        )


def test_default_host_matches_official_local_compose_router(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CVAT_HOST", raising=False)

    args = _parser().parse_args(["create", "--package-root", "package", "--report", "report.json"])

    assert args.host == "http://localhost:8080"
