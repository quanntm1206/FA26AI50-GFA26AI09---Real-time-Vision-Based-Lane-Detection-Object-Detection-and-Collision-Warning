from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence


MODEL_IDS = {"clrnet": "clrnet-r18", "laneatt": "laneatt-r18", "ufld": "ufld-r18"}
ROLE_MODELS = {
    "desktop_accuracy": "clrnet",
    "android_balanced": "laneatt",
    "fallback": "ufld",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def host_path(value: str | Path, *, platform_name: str | None = None) -> Path:
    text = str(value)
    platform_name = os.name if platform_name is None else platform_name
    match = re.match(r"^/mnt/([A-Za-z])/(.*)$", text)
    if platform_name == "nt" and match:
        drive, rest = match.groups()
        return Path(f"{drive.upper()}:/{rest}")
    return Path(text)


def _read(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _index(paths: Sequence[Path], required_status: str) -> dict[str, tuple[Path, dict[str, Any]]]:
    indexed: dict[str, tuple[Path, dict[str, Any]]] = {}
    for path in paths:
        payload = _read(path)
        model = str(payload.get("model", ""))
        if model not in MODEL_IDS or model in indexed:
            raise ValueError(f"invalid or duplicate model report: {path}")
        if payload.get("status") != required_status:
            raise ValueError(f"{model} report status must be {required_status}: {path}")
        indexed[model] = (path, payload)
    if set(indexed) != set(MODEL_IDS):
        raise ValueError(f"reports must cover {sorted(MODEL_IDS)}")
    return indexed


def _comparison_rows(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    if payload.get("selection_split") != "validation" or payload.get("test_used_for_selection") is not False:
        raise ValueError("comparison must be frozen from validation only")
    selected: dict[str, dict[str, Any]] = {}
    for model, model_id in MODEL_IDS.items():
        source_key = "seed17_screening" if model == "ufld" else "confirmation_runs"
        rows = payload.get(source_key, [])
        candidates = [
            row for row in rows
            if row.get("model_id") == model_id
            and row.get("split") == "validation"
            and row.get("selection_split") == "validation"
            and row.get("test_used_for_selection") is False
            and row.get("evidence_pass") is True
        ]
        if not candidates:
            raise ValueError(f"missing validation evidence for {model_id}")
        selected[model] = max(candidates, key=lambda row: (float(row["f1"]), -int(row.get("seed", 0))))
    return selected


def _verify_file(path_value: str, expected_hash: str, label: str) -> Path:
    path = host_path(path_value)
    if not path.is_file():
        raise FileNotFoundError(f"{label}: {path}")
    actual = sha256(path)
    if actual.lower() != expected_hash.lower():
        raise ValueError(f"{label} hash mismatch")
    return path


def build_manifest(
    *,
    comparison_path: Path,
    export_reports: Sequence[Path],
    validation_reports: Sequence[Path],
    a73_timing_report: Path | None,
) -> dict[str, Any]:
    comparison = _read(comparison_path)
    rows = _comparison_rows(comparison)
    exports = _index(export_reports, "success")
    validations = _index(validation_reports, "pass")

    a73_payload = _read(a73_timing_report) if a73_timing_report is not None else None
    a73_pass = bool(a73_payload and a73_payload.get("status") == "pass" and a73_payload.get("device") == "Samsung A73")
    roles: dict[str, Any] = {}
    for role, model in ROLE_MODELS.items():
        export_path, export = exports[model]
        validation_path, validation = validations[model]
        row = rows[model]
        checkpoint = _verify_file(str(export["checkpoint"]), str(export["checkpoint_sha256"]), f"{model} checkpoint")
        config = _verify_file(str(export["config"]), str(export["config_sha256"]), f"{model} config")
        onnx = _verify_file(
            str(export["export"]["onnx_path"]),
            str(export["export"]["onnx_sha256"]),
            f"{model} ONNX",
        )
        decision = "frozen"
        if role == "android_balanced" and not a73_pass:
            decision = "pending_device_timing"
        roles[role] = {
            "decision": decision,
            "model": model,
            "model_id": MODEL_IDS[model],
            "run_id": row["run_id"],
            "seed": row.get("seed"),
            "validation_f1": row["f1"],
            "onnx_validation_f1": validation["f1_delta_gate"]["onnx_f1"],
            "onnx_f1_delta_percentage_point": validation["f1_delta_gate"]["delta_percentage_point"],
            "validation_coverage": validation["coverage"]["observed"],
            "desktop_runtime": {
                "p50_latency_ms": row.get("p50_latency_ms"),
                "p95_latency_ms": row.get("p95_latency_ms"),
                "fps": row.get("fps"),
                "peak_vram_mb": row.get("peak_vram_mb"),
                "gpu": row.get("gpu"),
            },
            "checkpoint": str(checkpoint.resolve()),
            "checkpoint_sha256": export["checkpoint_sha256"],
            "config": str(config.resolve()),
            "config_sha256": export["config_sha256"],
            "onnx": str(onnx.resolve()),
            "onnx_sha256": export["export"]["onnx_sha256"],
            "source_revision": export["source_revision"],
            "environment": export.get("environment", {}),
            "preprocess_decoder_contract": export["preprocess_decoder_contract"],
            "coordinate_fixture_hashes": [
                fixture["decoded_lanes_sha256"]
                for fixture in export.get("fixtures", [])
                if isinstance(fixture, dict) and fixture.get("decoded_lanes_sha256")
            ],
            "export_report": str(export_path.resolve()),
            "export_report_sha256": sha256(export_path),
            "validation_report": str(validation_path.resolve()),
            "validation_report_sha256": sha256(validation_path),
        }

    return {
        "schema": "quan-lane-deployment-freeze-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "pass" if a73_pass else "blocked_a73_timing",
        "selection_split": "validation",
        "test_used_for_selection": False,
        "claims": {
            "culane": "standalone validation detection metrics",
            "desktop": "RTX 5060 Ti runtime and exported-runtime parity",
            "a73": "pending; no physical-device performance or centimetre-accuracy claim",
            "ego_path": "structural downstream proxy, not accuracy",
        },
        "roles": roles,
        "a73_timing": None if a73_timing_report is None else {
            "path": str(a73_timing_report.resolve()),
            "sha256": sha256(a73_timing_report),
            "status": a73_payload.get("status"),
        },
        "fallback_policy": {
            "activate": "use UFLD-R18 when the selected deployment model cannot create a valid session or misses its device gate",
            "fail_closed": "do not emit metric lane outputs until model hash, session, calibration and fresh output are valid",
        },
        "blockers": [] if a73_pass else ["A73_DEVICE_TIMING_REQUIRED_FOR_ANDROID_BALANCED_FREEZE"],
    }


def _write_memo(path: Path, manifest: dict[str, Any]) -> None:
    lines = [
        "# Quân Step B - Lane deployment selection memo",
        "",
        f"- Status: `{manifest['status']}`",
        "- Selection uses CULane validation only; test data was not used for selection or tuning.",
        "- CULane, Desktop, ego-path proxy and Samsung A73 claims remain separate.",
        "",
        "## Roles",
        "",
        "| Role | Model | Decision | Validation F1 | ONNX F1 | Delta (pp) |",
        "|---|---|---|---:|---:|---:|",
    ]
    for role, item in manifest["roles"].items():
        lines.append(
            f"| `{role}` | `{item['model_id']}` | `{item['decision']}` | "
            f"{item['validation_f1']:.6f} | {item['onnx_validation_f1']:.6f} | "
            f"{item['onnx_f1_delta_percentage_point']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Blockers",
            "",
            *(f"- `{blocker}`" for blocker in manifest["blockers"]),
            "" if manifest["blockers"] else "- None.",
        ]
    )
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Freeze Quân lane deployment roles from validation evidence.")
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--export-report", type=Path, action="append", required=True)
    parser.add_argument("--validation-report", type=Path, action="append", required=True)
    parser.add_argument("--a73-timing-report", type=Path)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manifest = build_manifest(
        comparison_path=args.comparison,
        export_reports=args.export_report,
        validation_reports=args.validation_report,
        a73_timing_report=args.a73_timing_report,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _write_memo(args.output_markdown, manifest)
    print(json.dumps({"status": manifest["status"], "manifest": str(args.output_json)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
