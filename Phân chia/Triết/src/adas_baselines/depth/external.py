"""Local-only configuration for official monocular metric-depth repositories."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from adas_baselines.adapters import BaseAdapter


@dataclass(frozen=True, slots=True)
class ExternalDepthSpec:
    name: str
    repository_url: str
    paper_url: str
    revision: str
    checkpoint: str
    scale_type: str = "metric"
    units: str = "m"
    auto_download: bool = False
    command: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for field_name in ("name", "repository_url", "paper_url", "revision", "checkpoint"):
            if not str(getattr(self, field_name)).strip():
                raise ValueError(f"{field_name} must be non-empty")
        if self.scale_type not in {"metric", "relative"}:
            raise ValueError("scale_type must be metric or relative")
        if self.auto_download:
            raise ValueError("external baselines must never download implicitly")
        if not isinstance(self.command, (tuple, list)) or any(
            not isinstance(part, str) or not part for part in self.command
        ):
            raise ValueError("command must contain non-empty strings")
        object.__setattr__(self, "command", tuple(self.command))

    def validate_local(self, repository_path: Path) -> None:
        if not repository_path.is_dir():
            raise FileNotFoundError(f"official repository is not available locally: {repository_path}")
        checkpoint_path = repository_path / self.checkpoint
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"checkpoint is not available locally: {checkpoint_path}")
        if self.revision.startswith("PIN_") or self.revision.startswith("TODO_"):
            raise ValueError("revision must be replaced with a reviewed commit or tag")


def load_depth_spec(path: str | Path) -> ExternalDepthSpec:
    """Load a JSON-compatible YAML file without adding a YAML runtime dependency."""
    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot load depth config {source}: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError("depth config must be a JSON object")
    allowed = {
        "name",
        "repository_url",
        "paper_url",
        "revision",
        "checkpoint",
        "scale_type",
        "units",
        "auto_download",
        "command",
    }
    unknown = set(payload) - allowed
    required = {"name", "repository_url", "paper_url", "revision", "checkpoint"}
    missing = required - set(payload)
    if unknown or missing:
        raise ValueError(f"invalid depth config keys; unknown={sorted(unknown)}, missing={sorted(missing)}")
    if "command" in payload:
        payload["command"] = tuple(payload["command"])
    return ExternalDepthSpec(**payload)


class ExternalDepthAdapter(BaseAdapter):
    """Explicit command wrapper around a reviewed local upstream checkout."""

    def __init__(self, spec: ExternalDepthSpec, repository_path: str | Path) -> None:
        super().__init__()
        self.spec = spec
        self.repository_path = Path(repository_path)
        self.name = spec.name

    def build_command(self, *, input_path: str | Path, output_path: str | Path) -> list[str]:
        self.spec.validate_local(self.repository_path)
        if not self.spec.command:
            raise ValueError("configure an explicit upstream inference command")
        values = {
            "repo": str(self.repository_path.resolve()),
            "checkpoint": str((self.repository_path / self.spec.checkpoint).resolve()),
            "input": str(Path(input_path).resolve()),
            "output": str(Path(output_path).resolve()),
        }
        try:
            return [part.format_map(values) for part in self.spec.command]
        except KeyError as error:
            raise ValueError(f"unsupported command placeholder: {error.args[0]}") from error

    def _load(self) -> None:
        self.spec.validate_local(self.repository_path)
        if not self.spec.command:
            raise ValueError("configure an explicit upstream inference command")

    def _predict(self, frame: Any, *, frame_id: str, timestamp_seconds: float):
        raise RuntimeError("external depth adapters are batch command wrappers; call build_command()")
