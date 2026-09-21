"""Deterministic hashing and run-manifest helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .contracts import ExperimentContext, RunManifest, ValidationError, _relative_path


def sha256_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_run_manifest(
    root: str | Path,
    *,
    run_id: str,
    created_at: str,
    adapter: str,
    source: str,
    artifacts: dict[str, str],
    experiment: ExperimentContext,
    metadata: dict[str, Any] | None = None,
) -> RunManifest:
    base = Path(root).resolve()
    if not isinstance(artifacts, dict) or any(not isinstance(name, str) for name in artifacts):
        raise ValidationError("artifacts must be an object with string keys")
    normalized_artifacts = {
        name: _relative_path(relative_path, f"artifacts[{name!r}]")
        for name, relative_path in artifacts.items()
    }
    hashes: dict[str, str] = {}
    for relative_path in sorted(set(normalized_artifacts.values())):
        path = (base / Path(*Path(relative_path).parts)).resolve()
        if not path.is_relative_to(base):
            raise ValidationError(f"artifact resolves outside root: {relative_path}")
        if not path.is_file():
            raise FileNotFoundError(path)
        hashes[relative_path] = sha256_file(path)
    return RunManifest(
        run_id,
        created_at,
        adapter,
        source,
        dict(sorted(normalized_artifacts.items())),
        hashes,
        experiment,
        metadata={} if metadata is None else metadata,
    )


def build_manifest(
    root: str | Path,
    *,
    run_id: str,
    created_at: str,
    adapter: str,
    source: str,
    artifacts: dict[str, str],
    experiment: ExperimentContext,
    metadata: dict[str, Any] | None = None,
) -> RunManifest:
    """Backward-compatible name for :func:`build_run_manifest`."""
    return build_run_manifest(
        root,
        run_id=run_id,
        created_at=created_at,
        adapter=adapter,
        source=source,
        artifacts=artifacts,
        experiment=experiment,
        metadata=metadata,
    )


def write_manifest(path: str | Path, manifest: RunManifest) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(manifest.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return destination


def load_manifest(path: str | Path) -> RunManifest:
    with Path(path).open(encoding="utf-8") as stream:
        return RunManifest.from_dict(json.load(stream))


def validate_manifest_files(path: str | Path) -> list[str]:
    manifest_path = Path(path)
    manifest = load_manifest(manifest_path)
    errors: list[str] = []
    for relative_path, expected_hash in sorted(manifest.file_hashes.items()):
        artifact = manifest_path.parent / relative_path
        if not artifact.is_file():
            errors.append(f"missing file: {relative_path}")
        elif sha256_file(artifact) != expected_hash:
            errors.append(f"hash mismatch: {relative_path}")
    return errors
