"""Deterministic hashing and run-manifest helpers."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .contracts import ExperimentContext, RunManifest, ValidationError, _relative_path


_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
_EVIDENCE_GROUND_TRUTH = {
    "kitti": "dataset",
    "carla": "simulator",
    "a73": "none",
}
_EVIDENCE_CLAIM_SCOPES = {
    "kitti": {"quantitative"},
    "carla": {"quantitative", "qualitative"},
    "a73": {"quantitative", "qualitative"},
}


@dataclass(frozen=True, slots=True)
class EvidenceMetadata:
    """Artifact-only provenance for claims made from an experiment run."""

    evidence_domain: str
    ground_truth_type: str
    claim_scope: str
    model_hash: str
    calibration_hash: str | None
    protocol_version: str

    def __post_init__(self) -> None:
        for name in (
            "evidence_domain",
            "ground_truth_type",
            "claim_scope",
            "model_hash",
            "protocol_version",
        ):
            if not isinstance(getattr(self, name), str):
                raise ValidationError(f"{name} must be a string")
        if self.calibration_hash is not None and not isinstance(
            self.calibration_hash, str
        ):
            raise ValidationError("calibration_hash must be null or a string")
        expected_ground_truth = _EVIDENCE_GROUND_TRUTH.get(self.evidence_domain)
        if expected_ground_truth is None:
            raise ValidationError(f"unsupported evidence_domain: {self.evidence_domain!r}")
        if self.ground_truth_type != expected_ground_truth:
            raise ValidationError(
                f"{self.evidence_domain} evidence requires "
                f"ground_truth_type={expected_ground_truth!r}"
            )
        if self.claim_scope not in _EVIDENCE_CLAIM_SCOPES[self.evidence_domain]:
            raise ValidationError(
                f"unsupported claim_scope for {self.evidence_domain}: "
                f"{self.claim_scope!r}"
            )
        if not _SHA256_PATTERN.fullmatch(self.model_hash):
            raise ValidationError("model_hash must be a lowercase SHA-256 digest")
        if self.calibration_hash is not None and not _SHA256_PATTERN.fullmatch(
            self.calibration_hash
        ):
            raise ValidationError(
                "calibration_hash must be null or a lowercase SHA-256 digest"
            )
        if self.protocol_version != "1.0":
            raise ValidationError(
                f"unsupported evidence protocol_version: {self.protocol_version!r}"
            )

    def to_dict(self) -> dict[str, str | None]:
        return {
            "evidence_domain": self.evidence_domain,
            "ground_truth_type": self.ground_truth_type,
            "claim_scope": self.claim_scope,
            "model_hash": self.model_hash,
            "calibration_hash": self.calibration_hash,
            "protocol_version": self.protocol_version,
        }

    @classmethod
    def from_dict(cls, value: Any) -> EvidenceMetadata:
        if not isinstance(value, dict):
            raise ValidationError("metadata.evidence must be an object")
        expected = {
            "evidence_domain",
            "ground_truth_type",
            "claim_scope",
            "model_hash",
            "calibration_hash",
            "protocol_version",
        }
        actual = set(value)
        if actual != expected:
            missing = sorted(expected - actual)
            extra = sorted(actual - expected)
            details = []
            if missing:
                details.append(f"missing: {', '.join(missing)}")
            if extra:
                details.append(f"unexpected: {', '.join(extra)}")
            raise ValidationError(f"invalid metadata.evidence ({'; '.join(details)})")
        return cls(**value)


def evidence_from_manifest(manifest: RunManifest) -> EvidenceMetadata | None:
    raw = manifest.metadata.get("evidence")
    if raw is None:
        return None
    # Metadata was historically open-ended. Only protocol 1.0 claims reserve
    # the new field names and activate the strict schema.
    reserved_fields = {
        "evidence_domain",
        "ground_truth_type",
        "claim_scope",
        "model_hash",
        "calibration_hash",
        "protocol_version",
    }
    if not isinstance(raw, dict) or not (set(raw) & reserved_fields):
        return None
    evidence = EvidenceMetadata.from_dict(raw)
    model_artifact = manifest.artifacts.get("models") or manifest.artifacts.get("model")
    if model_artifact is None:
        raise ValidationError("evidence requires a models or model artifact")
    if manifest.file_hashes[model_artifact] != evidence.model_hash:
        raise ValidationError("model_hash must match the models or model artifact")
    if evidence.calibration_hash is not None:
        calibration_artifact = manifest.artifacts.get("calibration")
        if calibration_artifact is None:
            raise ValidationError("calibration_hash requires a calibration artifact")
        if manifest.file_hashes[calibration_artifact] != evidence.calibration_hash:
            raise ValidationError("calibration_hash must match the calibration artifact")
    return evidence


def sha256_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_models_manifest(
    root: str | Path,
    destination: str,
    models: dict[str, str],
) -> Path:
    """Write a deterministic bundle manifest for an integrated deployment."""
    base = Path(root).resolve()
    relative_destination = _relative_path(destination, "models manifest destination")
    if not isinstance(models, dict) or not models:
        raise ValidationError("models must be a non-empty object")
    normalized: dict[str, dict[str, str]] = {}
    resolved_model_paths: set[Path] = set()
    for model_id, relative_path in sorted(models.items()):
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValidationError("model ids must be non-empty strings")
        normalized_path = _relative_path(relative_path, f"models[{model_id!r}]")
        model_path = (base / Path(*Path(normalized_path).parts)).resolve()
        if not model_path.is_relative_to(base):
            raise ValidationError(f"model resolves outside root: {normalized_path}")
        if not model_path.is_file():
            raise FileNotFoundError(model_path)
        normalized[model_id] = {
            "path": normalized_path,
            "sha256": sha256_file(model_path),
        }
        resolved_model_paths.add(model_path)
    output = (base / Path(*Path(relative_destination).parts)).resolve()
    if not output.is_relative_to(base):
        raise ValidationError("models manifest resolves outside root")
    if output in resolved_model_paths:
        raise ValidationError("models manifest destination must not overwrite a model")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {"protocol_version": "1.0", "models": normalized},
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return output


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
    evidence: EvidenceMetadata | None = None,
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
    if metadata is not None and not isinstance(metadata, dict):
        raise ValidationError("metadata must be an object")
    resolved_metadata = {} if metadata is None else dict(metadata)
    if "evidence" in resolved_metadata:
        raise ValidationError("metadata.evidence must be supplied through evidence")
    if evidence is not None:
        resolved_metadata["evidence"] = evidence.to_dict()
    manifest = RunManifest(
        run_id,
        created_at,
        adapter,
        source,
        dict(sorted(normalized_artifacts.items())),
        hashes,
        experiment,
        metadata=resolved_metadata,
    )
    evidence_from_manifest(manifest)
    models_relative_path = manifest.artifacts.get("models")
    if evidence is not None and models_relative_path is not None:
        model_errors = _validate_models_manifest(
            base / models_relative_path,
            artifact_root=base,
        )
        if model_errors:
            raise ValidationError("; ".join(model_errors))
    return manifest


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
    evidence: EvidenceMetadata | None = None,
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
        evidence=evidence,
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
        manifest = RunManifest.from_dict(json.load(stream))
    evidence_from_manifest(manifest)
    return manifest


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
    models_relative_path = manifest.artifacts.get("models")
    if models_relative_path is not None:
        errors.extend(
            _validate_models_manifest(
                manifest_path.parent / models_relative_path,
                artifact_root=manifest_path.parent,
            )
        )
    return errors


def _validate_models_manifest(path: Path, *, artifact_root: Path) -> list[str]:
    if not path.is_file():
        return []  # The outer file check already reports the missing bundle.
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        return [f"invalid models manifest: {error}"]
    if not isinstance(payload, dict) or set(payload) != {"protocol_version", "models"}:
        return ["invalid models manifest schema"]
    if payload["protocol_version"] != "1.0" or not isinstance(payload["models"], dict):
        return ["invalid models manifest schema"]
    if not payload["models"]:
        return ["models manifest must declare at least one model"]
    errors: list[str] = []
    for model_id, entry in sorted(payload["models"].items()):
        if not isinstance(model_id, str) or not isinstance(entry, dict):
            errors.append("invalid models manifest entry")
            continue
        if set(entry) != {"path", "sha256"}:
            errors.append(f"invalid models manifest entry: {model_id}")
            continue
        try:
            relative_path = _relative_path(entry["path"], f"models[{model_id!r}].path")
        except (TypeError, ValueError) as error:
            errors.append(f"invalid model path: {model_id}: {error}")
            continue
        expected_hash = entry["sha256"]
        if not isinstance(expected_hash, str) or not _SHA256_PATTERN.fullmatch(expected_hash):
            errors.append(f"invalid model hash: {model_id}")
            continue
        model_path = artifact_root / relative_path
        if not model_path.is_file():
            errors.append(f"missing model file: {relative_path}")
        elif sha256_file(model_path) != expected_hash:
            errors.append(f"model hash mismatch: {relative_path}")
    return errors
