"""Build a diagnostic, non-human Lane Legal review packet and A73 capture checklist."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
from pathlib import Path
from typing import Any

from PIL import Image


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _jsonl(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        image_id = row.get("image_id") if isinstance(row, dict) else None
        if not isinstance(image_id, str) or not image_id or image_id in rows:
            raise ValueError(f"invalid or duplicate image_id in {path.name}:{number}")
        rows[image_id] = row
    return rows


def _verified_file(path: Path, expected: str) -> str:
    if not isinstance(expected, str) or len(expected) != 64:
        raise ValueError(f"missing valid SHA-256 for {path}")
    actual = _sha256(path)
    if actual != expected:
        raise ValueError(f"sha256 mismatch for {path}: {actual} != {expected}")
    return actual


def _group_semantics(row: dict[str, Any], group_id: str) -> dict[str, Any]:
    groups = row.get("boundary_groups")
    markings = row.get("markings")
    if not isinstance(groups, list) or not isinstance(markings, list):
        raise ValueError(f"missing boundary groups or markings: {row['image_id']}")
    matches = [group for group in groups if group.get("boundary_group_id") == group_id]
    if len(matches) != 1:
        raise ValueError(f"missing or duplicate group {group_id} in {row['image_id']}")
    group = matches[0]
    ids = group.get("marking_ids")
    marks = [mark for mark in markings if mark.get("marking_id") in ids] if isinstance(ids, list) else []
    if not marks or len(marks) != len(ids):
        raise ValueError(f"missing markings for group {group_id} in {row['image_id']}")
    def unique(field: str) -> str:
        values = sorted({str(mark.get(field, "unknown")) for mark in marks})
        return values[0] if len(values) == 1 else "mixed"
    return {
        "group_id": group_id,
        "marking_ids": ids,
        "review_status": [mark.get("review_status") for mark in marks],
        "style": unique("style"),
        "color": unique("color"),
        "multiplicity": group.get("multiplicity", "unknown"),
        "ego_relation": group.get("ego_relation", "other"),
        "direction_role": group.get("direction_role", "unknown"),
    }


def _capture_checklist(protocol: dict[str, Any], protocol_path: Path, protocol_hash: str) -> str:
    capture = protocol["capture"]
    split = protocol["split"]
    reprojection = protocol["reprojection"]
    return f"""# A73 capture and physical ground-control checklist — NOT measured

Source protocol: `{protocol_path}` (`sha256={protocol_hash}`; schema `{protocol['schema']}`).
Current gate: **A73/ADB and measured hardware evidence missing**. Do not create a camera profile from placeholders. Reprojection pixels alone are not centimetre accuracy.

## Hardware and safety

- [ ] A73 connected; `adb devices` shows an authorized device; record serial and screenshot. If absent/unauthorized, stop.
- [ ] Lock camera/lens ID, resolution, rotation, crop, stabilization, autofocus and exposure; record a camera-contract probe from the actual pipeline.
- [ ] Rigid mount fixed and marked; record mount ID and three remove/reinstall trials. Measure height, pitch, roll, yaw and lateral offset for each trial.
- [ ] Print checkerboard, count **inner** columns/rows and measure physical square size with a ruler/caliper; save measurement and photograph.
- [ ] Use a flat, traffic-free site. Place ground-control marks at measured lateral offsets **-50, -30, -20, -10, -5, 0, 5, 10, 20, 30, 50 cm** across measured distance bins; record ruler/laser accuracy, slope/level and timestamp. Do not test on open traffic.

## Intrinsic capture and profile

- [ ] Capture at least **{capture['target_valid_views']} valid views** across center/corners, near/far, clockwise/counterclockwise roll and positive/negative pitch per protocol. Keep raw images and SHA-256 hashes.
- [ ] Keep a deterministic held-out set (minimum **{split['minimum_calibration_views']}** calibration and **{split['minimum_holdout_views']}** holdout views). Reject blurred/partial/duplicate views with reasons; never tune to held-out error.
- [ ] Run `python scripts/calibrate_a73_camera.py --help`; then pass measured `--images`, `--columns`, `--rows`, `--square-size-m`, `--camera-id`, `--camera-height-m`, `--camera-pitch-deg`, `--camera-roll-deg`, `--rotation-degrees`, `--protocol`, `--profile-output`, and `--report-output`. Fill optional crop/stabilization/yaw/offset from the actual camera contract and measurements.
- [ ] Inspect per-view outliers and calibration/holdout means. Target **{reprojection['quality_target_px']} px**, hard gate **{reprojection['hard_gate_px']} px**; a passing intrinsic gate is *not* centimetre validation.

## Physical validation before numeric output

- [ ] Record image pixel, measured ground-control offset/distance, predicted offset, absolute error, device pose/mount trial, uncertainty and operating-condition bin for each trial.
- [ ] Repeat across distance, lighting, slope and all mount trials; compute signed bias, MAE and P95 absolute error per bin. Preserve raw rows and hashes.
- [ ] Enable numeric centimetre clearance only inside a validated operating domain with **P95 absolute error <=10 cm**; otherwise output JSON `null` with a reason code. Never extrapolate from checkerboard reprojection.
"""


def build_packet(
    source_root: Path,
    data_root: Path,
    protocol_path: Path,
    output_root: Path,
    *,
    expected_frames: int = 36,
    expected_disagreements: int = 15,
) -> dict[str, Any]:
    """Verify frozen inputs completely before creating any output."""
    source_root = source_root.resolve()
    data_root = data_root.resolve()
    if output_root.exists():
        raise FileExistsError(f"refusing to overwrite output: {output_root}")
    status_path = source_root / "independent_agent_annotation_status.json"
    status = _json(status_path)
    if status.get("human_ground_truth") is not False or status.get("release_grade") is not False:
        raise ValueError("source status must explicitly be non-human and non-release-grade")
    validation = status.get("schema_validation", {})
    if validation.get("a") != "pass" or validation.get("b") != "pass" or validation.get("error_count") != 0:
        raise ValueError("source schema validation did not pass")
    names = ("annotator_a.jsonl", "annotator_b.jsonl", "agent_overlap_agreement.json")
    expectations = (
        status["annotators"]["a"]["sha256"],
        status["annotators"]["b"]["sha256"],
        status["overlap_agreement"]["report_sha256"],
    )
    for key, name in (("a", names[0]), ("b", names[1])):
        if status["annotators"][key].get("output") != name:
            raise ValueError(f"unexpected annotator {key} source filename")
    if status["overlap_agreement"].get("report") != names[2]:
        raise ValueError("unexpected agreement report filename")
    source_hashes = {name: _verified_file(source_root / name, sha) for name, sha in zip(names, expectations, strict=True)}
    source_hashes[status_path.name] = _sha256(status_path)
    a, b = _jsonl(source_root / names[0]), _jsonl(source_root / names[1])
    agreement = _json(source_root / names[2])
    queue = agreement.get("adjudication_queue")
    if not isinstance(queue, list) or len(b) != expected_frames or len(queue) != expected_disagreements:
        raise ValueError("overlap frame or disagreement count mismatch")
    if set(b) - set(a):
        raise ValueError("review frames are not a subset of primary frames")
    if (status["overlap_agreement"].get("frames") != expected_frames
        or status["overlap_agreement"].get("adjudication_items") != expected_disagreements
        or agreement.get("summary", {}).get("primary_frames") != expected_frames
        or agreement.get("summary", {}).get("review_frames") != expected_frames
        or agreement.get("summary", {}).get("adjudication_items") != expected_disagreements):
        raise ValueError("status/agreement counts disagree")
    frames: list[dict[str, Any]] = []
    image_paths: dict[str, Path] = {}
    for image_id in sorted(b):
        first, second = a[image_id], b[image_id]
        if first.get("annotation_review", {}).get("human_verified") is not False:
            raise ValueError(f"primary human_verified must be false: {image_id}")
        if second.get("annotation_review", {}).get("human_verified") is True:
            raise ValueError(f"review human_verified unexpectedly true: {image_id}")
        for field in ("image_path", "image_sha256", "split", "width", "height"):
            if first.get(field) != second.get(field):
                raise ValueError(f"annotator source mismatch {image_id}: {field}")
        if first["split"] not in ("train", "val"):
            raise ValueError(f"sealed or invalid split in overlap: {image_id}")
        path = (data_root / first["image_path"]).resolve()
        if not path.is_relative_to(data_root):
            raise ValueError(f"image path escapes data root: {image_id}")
        try:
            _verified_file(path, first["image_sha256"])
        except ValueError as exc:
            raise ValueError(f"image_sha256 mismatch for {image_id}: {exc}") from exc
        image_paths[image_id] = path
        frames.append({"image_id": image_id, "split": first["split"], "image_path": str(path),
                       "image_sha256": first["image_sha256"], "human_verified": False})
    disagreements: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for item in queue:
        image_id = item.get("image_id")
        if image_id not in b or item.get("reason") != "semantic_disagreement":
            raise ValueError("invalid disagreement image/reason")
        primary_id, review_id = item.get("primary_group_id"), item.get("review_group_id")
        key = (image_id, primary_id, review_id)
        if key in seen:
            raise ValueError(f"duplicate disagreement: {key}")
        seen.add(key)
        fields = item.get("fields")
        if not isinstance(fields, list) or not fields or not set(fields) <= {"color", "style", "multiplicity", "ego_relation", "direction_role"}:
            raise ValueError("invalid disagreement fields")
        disagreements.append({"image_id": image_id, "fields": fields, "reason": item["reason"],
                              "primary": _group_semantics(a[image_id], primary_id),
                              "review": _group_semantics(b[image_id], review_id),
                              "human_verified": False, "adjudication_status": "pending_human"})
    protocol = _json(protocol_path)
    if protocol.get("schema") != "quan-a73-calibration-protocol-v1":
        raise ValueError("wrong calibration protocol schema")
    protocol_hash = _sha256(protocol_path)
    packet = {"schema": "quan-phase-a-legal-calibration-review-v1", "status": "software_ready_external_gates_pending",
              "allowed_use": "diagnostic pre-review only; no legal accuracy or physical-centimetre claim",
              "human_verified": False, "legal": {"L1": "provisional", "L2": "incomplete"},
              "counts": {"overlap_frames": len(frames), "semantic_disagreements": len(disagreements)},
              "source_root": str(source_root), "source_sha256": source_hashes, "data_root": str(data_root), "frames": frames,
              "disagreements": disagreements, "calibration_protocol": {"path": str(protocol_path.resolve()), "sha256": protocol_hash,
              "status": "hardware_measurement_pending"},
              "blockers": ["named_human_adjudicator_missing", "human_approved_validation_missing", "A73_ADB_and_physical_ground_control_missing"]}
    output_root.mkdir(parents=True)
    thumbnails = output_root / "thumbnails"
    thumbnails.mkdir()
    cards: list[str] = []
    by_frame: dict[str, list[dict[str, Any]]] = {}
    for item in disagreements:
        by_frame.setdefault(item["image_id"], []).append(item)
    for frame in frames:
        image_id = frame["image_id"]
        with Image.open(image_paths[image_id]) as image:
            image.convert("RGB").resize((320, round(image.height * 320 / image.width))).save(thumbnails / f"{image_id}.jpg", quality=82)
        notes = by_frame.get(image_id, [])
        label = "; ".join(f"{note['primary']['group_id']}: {','.join(note['fields'])}" for note in notes) or "No queued semantic disagreement"
        cards.append(f'<figure><img src="thumbnails/{html.escape(image_id)}.jpg" alt="{html.escape(image_id)}"><figcaption>{html.escape(image_id)} · {html.escape(frame["split"])} · {html.escape(label)} · agent pre-review only</figcaption></figure>')
    (output_root / "contacts.html").write_text("<!doctype html><html lang=\"vi\"><meta charset=\"utf-8\"><title>Lane Legal agent overlap — human review pending</title><style>body{font:16px system-ui;max-width:1100px;margin:auto}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:1rem}figure{margin:0}img{max-width:100%}</style><h1>36-frame agent overlap — NOT human ground truth</h1><p>All 15 queued cases require named human adjudication. Do not use to report legal F1.</p><main>" + "\n".join(cards) + "</main></html>\n", encoding="utf-8")
    (output_root / "A73_CAPTURE_CHECKLIST.md").write_text(_capture_checklist(protocol, protocol_path.resolve(), protocol_hash), encoding="utf-8")
    (output_root / "review_packet.json").write_text(json.dumps(packet, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return packet


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    packet = build_packet(args.source_root, args.data_root, args.protocol, args.output_root)
    print(json.dumps({"status": packet["status"], "counts": packet["counts"], "output_root": str(args.output_root.resolve())}))


if __name__ == "__main__":
    main()
