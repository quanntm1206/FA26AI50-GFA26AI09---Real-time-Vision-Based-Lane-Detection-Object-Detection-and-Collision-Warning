# vendored from FA26AI71-vision-adas@f4332e7:src/adas_baselines/lane/external.py
"""Configuration-only adapters for official external lane repositories."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from string import Formatter
from typing import Any, Mapping

from adas_baselines.adapters import BaseAdapter


class ExternalLaneConfigError(ValueError):
    """Raised when external repository metadata is incomplete or invalid."""


@dataclass(frozen=True, slots=True)
class SetupIssue:
    field: str
    message: str


@dataclass(frozen=True, slots=True)
class ExternalLaneConfig:
    name: str
    paper_url: str
    official_repo_url: str
    revision: str
    revision_status: str
    repository_path: Path | None
    checkpoint_path: Path | None
    command: tuple[str, ...]
    expected_output: Mapping[str, Any]
    readiness_status: str = "configured"


_FIELDS = {
    "name",
    "kind",
    "paper_url",
    "official_repo_url",
    "revision",
    "repository_path",
    "checkpoint_path",
    "command",
    "expected_output",
    "readiness",
    "notes",
}


def load_external_lane_config(path: str | Path) -> ExternalLaneConfig:
    """Load JSON-compatible YAML so the baseline has no mandatory YAML dependency."""
    source = Path(path)
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ExternalLaneConfigError(f"cannot load {source}: {exc}") from exc
    if not isinstance(data, dict):
        raise ExternalLaneConfigError("external lane config must be an object")
    unknown = set(data) - _FIELDS
    required = _FIELDS - {"kind", "notes", "readiness"}
    missing = required - set(data)
    if unknown or missing:
        raise ExternalLaneConfigError(f"invalid config keys; unknown={sorted(unknown)}, missing={sorted(missing)}")
    revision = data["revision"]
    if not isinstance(revision, dict) or set(revision) != {"value", "status"}:
        raise ExternalLaneConfigError("revision must contain exactly value and status")
    if revision["status"] not in {"pinned", "placeholder"}:
        raise ExternalLaneConfigError("revision.status must be pinned or placeholder")
    expected = data["expected_output"]
    if not isinstance(expected, dict) or expected.get("format") != "culane_lines":
        raise ExternalLaneConfigError("expected_output.format must be culane_lines")
    readiness = data.get("readiness", {"status": "configured"})
    if not isinstance(readiness, dict) or readiness.get("status") not in {"blocked", "configured"}:
        raise ExternalLaneConfigError("readiness.status must be blocked or configured")

    def optional_path(value: Any) -> Path | None:
        if value in (None, ""):
            return None
        candidate = Path(value)
        return candidate if candidate.is_absolute() else (source.parent / candidate).resolve()

    command = data["command"]
    if not isinstance(command, list) or any(not isinstance(part, str) or not part for part in command):
        raise ExternalLaneConfigError("command must be a list of non-empty strings")
    for key in ("name", "paper_url", "official_repo_url"):
        if not isinstance(data[key], str) or not data[key].strip():
            raise ExternalLaneConfigError(f"{key} must be a non-empty string")
    return ExternalLaneConfig(
        name=data["name"],
        paper_url=data["paper_url"],
        official_repo_url=data["official_repo_url"],
        revision=revision["value"],
        revision_status=revision["status"],
        repository_path=optional_path(data["repository_path"]),
        checkpoint_path=optional_path(data["checkpoint_path"]),
        command=tuple(command),
        expected_output=dict(expected),
        readiness_status=readiness["status"],
    )


class ExternalLaneAdapter(BaseAdapter):
    """Validates an upstream checkout but never downloads or copies upstream code."""

    name = "external-lane"

    def __init__(self, config: ExternalLaneConfig) -> None:
        super().__init__()
        self.config = config
        self.name = config.name

    def validate_local(self) -> tuple[SetupIssue, ...]:
        """Report readiness using local metadata only; never fetch or execute anything."""
        issues: list[SetupIssue] = []
        if self.config.revision_status != "pinned" or self.config.revision.startswith("TODO_"):
            issues.append(SetupIssue("revision", "pin a reviewed upstream commit or tag before use"))
        if self.config.repository_path is None or not self.config.repository_path.is_dir():
            issues.append(SetupIssue("repository_path", "set repository_path to an existing upstream checkout"))
        if self.config.checkpoint_path is None or not self.config.checkpoint_path.is_file():
            issues.append(SetupIssue("checkpoint_path", "set checkpoint_path to an existing model checkpoint"))
        if not self.config.command:
            issues.append(SetupIssue("command", "configure an explicit upstream inference command"))
        elif any(part.casefold().startswith(("http://", "https://")) for part in self.config.command):
            issues.append(SetupIssue("command", "remote command tokens are not allowed; use local executables and files"))
        else:
            placeholders = {
                field_name
                for part in self.config.command
                for _, field_name, _, _ in Formatter().parse(part)
                if field_name is not None
            }
            required = {"checkpoint", "input", "output"}
            missing = required - placeholders
            unsupported = placeholders - required - {"repo"}
            if missing or unsupported:
                detail = []
                if missing:
                    detail.append(f"missing {', '.join('{' + name + '}' for name in sorted(missing))}")
                if unsupported:
                    detail.append(f"unsupported {', '.join('{' + name + '}' for name in sorted(unsupported))}")
                issues.append(SetupIssue("command", "; ".join(detail)))
        return tuple(issues)

    def validate_setup(self) -> tuple[SetupIssue, ...]:
        """Backward-compatible alias for validate_local()."""
        return self.validate_local()

    def build_command(self, *, input_path: str | Path, output_path: str | Path) -> list[str]:
        self._require_loaded()
        issues = self.validate_local()
        if issues:
            details = "; ".join(f"{issue.field}: {issue.message}" for issue in issues)
            raise ExternalLaneConfigError(details)
        values = {
            "repo": str(self.config.repository_path.resolve()),
            "checkpoint": str(self.config.checkpoint_path.resolve()),
            "input": str(Path(input_path).resolve()),
            "output": str(Path(output_path).resolve()),
        }
        try:
            return [part.format_map(values) for part in self.config.command]
        except KeyError as exc:
            raise ExternalLaneConfigError(f"unsupported command placeholder: {exc.args[0]}") from exc

    def _load(self) -> None:
        issues = self.validate_local()
        if issues:
            raise ExternalLaneConfigError("; ".join(f"{item.field}: {item.message}" for item in issues))

    def _predict(self, frame, *, frame_id: str, timestamp_seconds: float):
        raise RuntimeError("External lane adapters are batch command wrappers; call build_command() explicitly.")


class UFLDAdapter(ExternalLaneAdapter):
    pass


class LaneATTAdapter(ExternalLaneAdapter):
    pass


class RESAAdapter(ExternalLaneAdapter):
    pass


class CLRNetAdapter(ExternalLaneAdapter):
    pass
