"""Finalize a hash-checked Lane Phase A software-only handoff from existing reports."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:  # module import in tests
    from scripts.audit_quan_phase_a import load_json, sha256, write_new
except ModuleNotFoundError:  # direct `python scripts/finalize_quan_phase_a.py`
    from audit_quan_phase_a import load_json, sha256, write_new


def summarize(core: Path, evidence: Path, pytest_log: Path, repo: Path) -> dict[str, Any]:
    files: dict[str, dict[str, Any]] = {}
    checks: dict[str, bool] = {}

    def check(name: str, value: bool) -> None:
        checks[name] = bool(value)

    def source(name: str, path: Path, expected: str | None = None) -> bool:
        exists = path.is_file()
        digest = sha256(path) if exists else None
        matched = exists and (expected is None or digest == expected)
        files[name] = {"path": str(path), "sha256": digest, "expected_sha256": expected, "verified": matched}
        check(f"source:{name}", matched)
        return matched

    core_files = {
        "inventory": core / "source_inventory.json",
        "decision": core / "desktop_decision.json",
        "gallery": evidence / "canny_gallery" / "index.json",
        "gallery_csv": evidence / "canny_gallery" / "index.csv",
        "legal": evidence / "legal_calibration" / "review_packet.json",
        "capture_checklist": evidence / "legal_calibration" / "A73_CAPTURE_CHECKLIST.md",
        "replay": evidence / "replay_verification" / "replay_verification.json",
        "pytest_log": pytest_log,
    }
    for name, path in core_files.items():
        source(name, path)
    missing = [name for name, path in core_files.items() if not path.is_file()]
    if missing:
        return {"schema": "quan-phase-a-software-handoff-v1", "status": "incomplete", "checks": checks,
                "blockers": [f"missing:{name}" for name in missing], "files": files}

    inventory = load_json(core_files["inventory"])
    decision = load_json(core_files["decision"])
    gallery = load_json(core_files["gallery"])
    legal = load_json(core_files["legal"])
    replay = load_json(core_files["replay"])
    check("core_audit", decision.get("status") == "pass" and not inventory.get("blockers") and
          len(inventory.get("checks", {})) >= 40 and all(inventory.get("checks", {}).values()))
    for name, record in inventory.get("files", {}).items():
        path = Path(record.get("path", ""))
        if path.is_file():
            source(f"frozen:{name}", path, record.get("sha256"))
        else:
            check(f"source:frozen:{name}", False)

    rows = gallery.get("rows", [])
    counts = gallery.get("selected_presence_counts", {})
    check("gallery_protocol", gallery.get("status") == "report_only_posthoc" and
          gallery.get("selection", {}).get("seed") == 17 and
          gallery.get("selection", {}).get("pre_registered") is True and
          gallery.get("selection", {}).get("nonrepresentative") is True and
          gallery.get("selected_count") == len(rows) == 51 and sum(counts.values()) == 51 and
          len({r.get("scenario") for r in rows}) == 9 and
          {r.get("presence_category") for r in rows} ==
          {"definite_miss", "definite_false_positive", "correct_empty", "both_present_unverified"})
    gallery_root = core_files["gallery"].parent
    seen: set[tuple[str, str]] = set()
    for index, row in enumerate(rows):
        sample = row.get("sample_id")
        key = (row.get("scenario", ""), sample or "")
        check(f"gallery:unique:{index}", bool(sample) and key not in seen and row.get("split") == "test" and
              bool(row.get("caption")) and row.get("taxonomy_status") in
              {"unverified", "official_scenario_context_only"})
        seen.add(key)
        for kind, path_key, hash_key in (("image", "image_path", "image_sha256"),
                                        ("gt", "gt_path", "gt_sha256"),
                                        ("prediction", "prediction_path", "prediction_sha256"),
                                        ("overlay", "overlay_path", "overlay_sha256")):
            raw_path = row.get(path_key)
            path = (gallery_root / raw_path) if kind == "overlay" and raw_path else Path(raw_path or "")
            if raw_path and row.get(hash_key):
                source(f"gallery:{index}:{kind}", path, row[hash_key])
            else:
                check(f"source:gallery:{index}:{kind}", False)

    frames = legal.get("frames", [])
    check("legal_reviewer_gate", legal.get("human_verified") is False and
          legal.get("legal", {}).get("L1") == "provisional" and legal.get("legal", {}).get("L2") == "incomplete" and
          legal.get("counts", {}).get("overlap_frames") == len(frames) == 36 and
          legal.get("counts", {}).get("semantic_disagreements") == len(legal.get("disagreements", [])) == 15 and
          all(f.get("human_verified") is False for f in frames))
    for index, frame in enumerate(frames):
        if frame.get("image_path") and frame.get("image_sha256"):
            source(f"legal:image:{index}", Path(frame["image_path"]), frame["image_sha256"])
        else:
            check(f"source:legal:image:{index}", False)
    for name, digest in legal.get("source_sha256", {}).items():
        source(f"legal:{name}", Path(legal.get("source_root", "")) / name, digest)
    protocol = legal.get("calibration_protocol", {})
    if protocol.get("path") and protocol.get("sha256"):
        source("calibration_protocol", Path(protocol["path"]), protocol["sha256"])
    else:
        check("source:calibration_protocol", False)

    check("replay_scope", replay.get("status") == "pass" and replay.get("frame_count") == 30 and
          replay.get("metric_valid_frame_count") == 30 and replay.get("projection_profile_kind") == "software_fixture" and
          replay.get("physical_cm_accuracy_claim") is False and replay.get("source_artifacts_mutated") is False and
          replay.get("original_image_pixel_grid") == "1640x590" and
          len(replay.get("synthetic_fail_closed_cases", [])) >= 5)
    for name, path_key, hash_key in (("fixture", "source_fixture_path", "source_fixture_sha256"),
                                     ("frozen_report", "frozen_report_path", "frozen_report_sha256"),
                                     ("frozen_records", "frozen_records_path", "frozen_records_sha256")):
        if replay.get(path_key) and replay.get(hash_key):
            source(f"replay:{name}", Path(replay[path_key]), replay[hash_key])
        else:
            check(f"source:replay:{name}", False)

    log_text = pytest_log.read_text(encoding="utf-8", errors="replace")
    summary_match = re.search(r"(?m)^\d+ passed(?:, \d+ skipped)? in [\d.]+s(?: \([^)]*\))?\s*$", log_text)
    check("full_python_tests", bool(summary_match) and "FAILED" not in log_text and "ERROR" not in log_text)
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, check=True,
                              capture_output=True, text=True).stdout.strip()
    code_paths = ["scripts/audit_quan_phase_a.py", "scripts/finalize_quan_phase_a.py",
                  "scripts/build_quan_canny_failure_gallery.py", "scripts/build_quan_phase_a_review_packet.py",
                  "scripts/run_quan_step_c_replay.py", "src/adas_baselines/lane/position.py"]
    for relative in code_paths:
        source(f"code:{relative}", repo / relative)
    blockers = [name for name, passed in checks.items() if not passed]
    return {
        "schema": "quan-phase-a-software-handoff-v1", "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "software_ready_external_gates_pending" if not blockers else "incomplete",
        "run_id": core.name, "source_run_id": evidence.name, "git_revision": revision,
        "checks": checks, "blockers": blockers, "files": files,
        "claims": {"culane": "frozen_baseline_evidence; no_new_training_or_test_selection",
                   "deployment": "Desktop ONNX parity validated; Android Balanced candidate awaiting A73 timing",
                   "replay": "30 recorded frames, software projection only, not physical centimetre accuracy",
                   "gallery": "stratified qualitative posthoc; not per-image evaluator accuracy",
                   "legal": "agent disagreement packet, not human ground truth or legal F1",
                   "calibration": "C0 protocol and synthetic fail-closed only, not physical profile",
                   "integration": "Object/Depth and live risk fusion belong to Phase B"},
        "external_gates": ["A73 device timing/thermal/camera and C1-C4 physical measurement",
                           "two named human label reviewers plus adjudicator for L1/L2 validation",
                           "Phase B integration with Object/Depth"],
        "full_python_test_command": "python -m pytest -q",
        "full_python_test_summary": summary_match.group(0).strip() if summary_match else None,
        "test_used_for_selection": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-run", type=Path, required=True)
    parser.add_argument("--evidence-run", type=Path, required=True)
    parser.add_argument("--pytest-log", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    result = summarize(args.core_run, args.evidence_run, args.pytest_log, args.repo_root)
    write_new(args.core_run / "phase_a_status.json", result)
    print(json.dumps({"status": result["status"], "checks": len(result["checks"]),
                      "blockers": result["blockers"]}, ensure_ascii=False))
    return 0 if result["status"] == "software_ready_external_gates_pending" else 2


if __name__ == "__main__":
    raise SystemExit(main())
