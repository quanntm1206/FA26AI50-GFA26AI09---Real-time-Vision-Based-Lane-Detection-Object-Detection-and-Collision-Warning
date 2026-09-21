"""Plan and execute CVAT task lifecycle operations for Lane Legal annotation."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from typing import Any, Sequence
from zipfile import ZipFile


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def build_create_plan(
    package_root: str | Path,
    *,
    name_prefix: str,
    include_sealed_test: bool = False,
) -> dict[str, Any]:
    root = Path(package_root)
    task_index_path = root / "task_index.json"
    if not task_index_path.is_file():
        raise FileNotFoundError(task_index_path)
    task_index = _read_json(task_index_path)
    if not isinstance(task_index, dict) or not isinstance(task_index.get("tasks"), dict):
        raise ValueError("task_index.json must contain a tasks object")
    label_schema = task_index.get("label_schema", "cvat_labels.json")
    labels_path = (root / label_schema).resolve()
    labels_path.relative_to(root.resolve())
    labels = _read_json(labels_path)
    if not isinstance(labels, list) or not labels:
        raise ValueError("CVAT label schema must contain at least one label")

    tasks: list[dict[str, Any]] = []
    excluded: list[str] = []
    for task_key, raw in sorted(task_index["tasks"].items()):
        if not isinstance(raw, dict):
            raise ValueError(f"task definition must be an object: {task_key}")
        package = raw.get("package")
        if not isinstance(package, str) or not package:
            raise ValueError(f"task is missing package: {task_key}")
        package_path = (root / package).resolve()
        package_path.relative_to(root.resolve())
        if not package_path.is_file():
            raise FileNotFoundError(package_path)
        sealed = package_path.relative_to(root.resolve()).parts[0] == "sealed_test"
        if sealed and not include_sealed_test:
            excluded.append(task_key)
            continue
        tasks.append(
            {
                "task_key": task_key,
                "name": f"{name_prefix} - {task_key}",
                "package": str(package_path),
                "count": int(raw.get("count", 0)),
                "role": raw.get("role"),
                "sealed_test": sealed,
            }
        )
    return {
        "package_root": str(root.resolve()),
        "labels": labels,
        "tasks": tasks,
        "excluded_sealed_tasks": excluded,
    }


def _load_sdk():
    try:
        from cvat_sdk import make_client, models
        from cvat_sdk.core.proxies.tasks import ResourceType
        from cvat_sdk.core.proxies.types import Location
    except ImportError as error:
        raise RuntimeError("Install the CVAT integration with: python -m pip install -e .[cvat]") from error
    return make_client, models, ResourceType, Location


def _model_labels(labels: list[dict[str, Any]], models: Any) -> list[Any]:
    converted = []
    for label in labels:
        attributes = [
            models.AttributeRequest(
                name=attribute["name"],
                input_type=models.InputTypeEnum(attribute["input_type"]),
                values=attribute.get("values", []),
                default_value=attribute.get("default_value", ""),
                mutable=bool(attribute.get("mutable", True)),
            )
            for attribute in label.get("attributes", [])
        ]
        converted.append(
            models.PatchedLabelRequest(
                name=label["name"],
                type=label.get("type", "any"),
                attributes=attributes,
            )
        )
    return converted


def _extract_images(package: Path, destination: Path) -> list[Path]:
    images: list[Path] = []
    names: set[str] = set()
    with ZipFile(package) as archive:
        for member in archive.infolist():
            relative = Path(member.filename)
            if member.is_dir() or not relative.parts or relative.parts[0] != "images":
                continue
            filename = relative.name
            if filename in names:
                raise ValueError(f"duplicate image filename in {package}: {filename}")
            names.add(filename)
            target = destination / filename
            with archive.open(member) as source, target.open("wb") as output:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    output.write(chunk)
            images.append(target)
    if not images:
        raise ValueError(f"CVAT package contains no images: {package}")
    return sorted(images)


def create_tasks(
    package_root: str | Path,
    *,
    host: str,
    name_prefix: str,
    execute: bool,
    include_sealed_test: bool,
    access_token: str | None,
    segment_size: int | None = None,
) -> dict[str, Any]:
    plan = build_create_plan(
        package_root,
        name_prefix=name_prefix,
        include_sealed_test=include_sealed_test,
    )
    report: dict[str, Any] = {"executed": False, "host": host, "plan": plan, "created_tasks": []}
    if not execute:
        return report
    if not access_token:
        raise ValueError("CVAT_ACCESS_TOKEN is required with --execute")
    if segment_size is not None and segment_size <= 0:
        raise ValueError("segment_size must be positive")

    make_client, models, resource_type, _ = _load_sdk()
    labels = _model_labels(plan["labels"], models)
    created: list[dict[str, Any]] = []
    with make_client(host, access_token=access_token) as client:
        for task_plan in plan["tasks"]:
            with TemporaryDirectory(prefix="lane-legal-cvat-") as temporary:
                resources = _extract_images(Path(task_plan["package"]), Path(temporary))
                spec_values: dict[str, Any] = {"name": task_plan["name"], "labels": labels}
                if segment_size is not None:
                    spec_values["segment_size"] = segment_size
                task = client.tasks.create_from_data(
                    spec=models.TaskWriteRequest(**spec_values),
                    resource_type=resource_type.LOCAL,
                    resources=resources,
                    data_params={"sorting_method": "lexicographical"},
                )
                created.append(
                    {
                        "task_key": task_plan["task_key"],
                        "task_id": task.id,
                        "name": task.name,
                        "url": f"{host.rstrip('/')}/tasks/{task.id}",
                        "sealed_test": task_plan["sealed_test"],
                    }
                )
    report["executed"] = True
    report["created_tasks"] = created
    return report


def inspect_task(*, host: str, task_id: int, access_token: str) -> dict[str, Any]:
    make_client, _, _, _ = _load_sdk()
    with make_client(host, access_token=access_token) as client:
        task = client.tasks.retrieve(task_id)
        jobs = task.get_jobs()
        return {
            "task_id": task.id,
            "name": task.name,
            "size": task.size,
            "labels": [label.name for label in task.get_labels()],
            "jobs": [
                {
                    "job_id": job.id,
                    "stage": str(job.stage),
                    "state": str(job.state),
                    "assignee": job.assignee.username if job.assignee else None,
                }
                for job in jobs
            ],
        }


def import_annotations(
    *, host: str, task_id: int, access_token: str, annotations: Path, format_name: str = "CVAT XML 1.1"
) -> dict[str, Any]:
    if not annotations.is_file():
        raise FileNotFoundError(annotations)
    make_client, _, _, _ = _load_sdk()
    with make_client(host, access_token=access_token) as client:
        task = client.tasks.retrieve(task_id)
        formats, _ = client.api_client.server_api.retrieve_annotation_formats()
        names = {item.name for item in formats.importers}
        if format_name not in names:
            raise ValueError(f"unsupported CVAT import format: {format_name}")
        task.import_annotations(format_name, annotations)
        return {"task_id": task.id, "imported": str(annotations.resolve()), "format": format_name}


def export_annotations(
    *, host: str, task_id: int, access_token: str, output: Path, format_name: str = "CVAT for images 1.1"
) -> dict[str, Any]:
    make_client, _, _, location = _load_sdk()
    output.parent.mkdir(parents=True, exist_ok=True)
    with make_client(host, access_token=access_token) as client:
        task = client.tasks.retrieve(task_id)
        formats, _ = client.api_client.server_api.retrieve_annotation_formats()
        names = {item.name for item in formats.exporters}
        if format_name not in names:
            raise ValueError(f"unsupported CVAT export format: {format_name}")
        task.export_dataset(format_name, output, include_images=False, location=location.LOCAL)
        return {"task_id": task.id, "exported": str(output.resolve()), "format": format_name}


def _write_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=os.environ.get("CVAT_HOST", "http://localhost:8080"))
    subparsers = parser.add_subparsers(dest="command", required=True)

    create = subparsers.add_parser("create")
    create.add_argument("--package-root", type=Path, required=True)
    create.add_argument("--name-prefix", default="Vietnam Lane Legal")
    create.add_argument("--include-sealed-test", action="store_true")
    create.add_argument("--segment-size", type=int)
    create.add_argument("--execute", action="store_true")
    create.add_argument("--report", type=Path, required=True)

    inspect = subparsers.add_parser("inspect")
    inspect.add_argument("--task-id", type=int, required=True)
    inspect.add_argument("--report", type=Path, required=True)

    import_command = subparsers.add_parser("import")
    import_command.add_argument("--task-id", type=int, required=True)
    import_command.add_argument("--annotations", type=Path, required=True)
    import_command.add_argument("--format", default="CVAT XML 1.1")
    import_command.add_argument("--report", type=Path, required=True)

    export = subparsers.add_parser("export")
    export.add_argument("--task-id", type=int, required=True)
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--format", default="CVAT for images 1.1")
    export.add_argument("--report", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = _parser().parse_args(argv)
    token = os.environ.get("CVAT_ACCESS_TOKEN")
    if args.command == "create":
        report = create_tasks(
            args.package_root,
            host=args.host,
            name_prefix=args.name_prefix,
            execute=args.execute,
            include_sealed_test=args.include_sealed_test,
            access_token=token,
            segment_size=args.segment_size,
        )
    else:
        if not token:
            raise ValueError("CVAT_ACCESS_TOKEN is required")
        if args.command == "inspect":
            report = inspect_task(host=args.host, task_id=args.task_id, access_token=token)
        elif args.command == "import":
            report = import_annotations(
                host=args.host,
                task_id=args.task_id,
                access_token=token,
                annotations=args.annotations,
                format_name=args.format,
            )
        else:
            report = export_annotations(
                host=args.host,
                task_id=args.task_id,
                access_token=token,
                output=args.output,
                format_name=args.format,
            )
    _write_report(args.report, report)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
