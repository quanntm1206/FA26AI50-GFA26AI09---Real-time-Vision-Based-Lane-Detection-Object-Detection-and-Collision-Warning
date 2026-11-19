"""Audit a near-wheel pose capture without turning pixels into crossing labels."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        return digest.hexdigest()


def expected_keys(protocol: dict) -> set[tuple[str, str]]:
    return {
        (f"development__curve__right__cross_return__s301__f{frame:03d}", mount)
        for mount in protocol["mounts"]
        for frame in protocol["frames"]
    }


def audit(protocol_path: Path, report_path: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite audit: {output}")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if protocol.get("schema") not in ("quan-near-wheel-runtime-view-preflight-v2", "quan-near-wheel-runtime-view-preflight-v4", "quan-near-wheel-runtime-view-preflight-v5"):
        raise ValueError("protocol schema mismatch")
    if report.get("schema") not in ("quan-near-wheel-render-capture-v2", "quan-near-wheel-render-capture-v3"):
        raise ValueError("capture schema mismatch")
    if report.get("status") != "captured_unreviewed":
        raise ValueError("capture not complete")
    if report.get("protocol_sha256") != sha256(protocol_path):
        raise ValueError("protocol hash mismatch")
    if report.get("warnings_enabled") is not False:
        raise ValueError("warning flag must be false")
    rows = report.get("rows")
    if not isinstance(rows, list) or len(rows) != protocol["expected_rows"]:
        raise ValueError("row count mismatch")
    keys = [(row["sample_id"], row["mount"]) for row in rows]
    if len(set(keys)) != len(keys) or set(keys) != expected_keys(protocol):
        raise ValueError("sample/mount coverage mismatch")

    width, height = protocol["frame_size"]
    capture_root = report_path.parent.resolve()
    seen_frames: set[int] = set()
    last_frame: dict[str, int] = {}
    last_timestamp: dict[str, int] = {}
    audited = []
    thumbnails = {}
    for row in rows:
        paths = {kind: (Path(row["paths"][kind]) if Path(row["paths"][kind]).is_absolute()
                        else capture_root.parent / row["paths"][kind]).resolve()
                 for kind in ("rgb", "semantic", "depth")}  # v3: runner writes paths relative to its cwd
        for kind, path in paths.items():
            if not path.is_relative_to(capture_root) or not path.is_file():
                raise ValueError(f"{kind} file missing or outside capture: {path}")
            if sha256(path) != row["sha256"].get(kind):
                raise ValueError(f"{kind} hash mismatch: {path}")
        rgb = cv2.imread(str(paths["rgb"]), cv2.IMREAD_COLOR)
        tags = cv2.imread(str(paths["semantic"]), cv2.IMREAD_UNCHANGED)
        with np.load(paths["depth"], allow_pickle=False) as archive:
            if set(archive.files) != {"depth_m"}:
                raise ValueError("depth archive schema mismatch")
            depth = archive["depth_m"]
        if rgb is None or rgb.shape != (height, width, 3):
            raise ValueError("RGB shape mismatch")
        if tags is None or tags.shape != (height, width) or tags.dtype != np.uint8:
            raise ValueError("semantic tags shape/type mismatch")
        if depth.shape != (height, width) or not np.isfinite(depth).all():
            raise ValueError("depth shape/non-finite mismatch")
        roadline = int(np.count_nonzero(tags == 24))
        car = int(np.count_nonzero(tags == 14))
        if roadline != row.get("roadline_pixels") or car != row.get("car_pixels"):
            raise ValueError("semantic pixel count mismatch")
        frame = row.get("frame")
        if not isinstance(frame, int) or frame <= 0 or frame in seen_frames:
            raise ValueError("invalid/duplicate CARLA frame")
        seen_frames.add(frame)
        if frame <= last_frame.get(row["mount"], 0):
            raise ValueError("non-monotonic frame within mount")
        last_frame[row["mount"]] = frame
        timestamp = row.get("timestamp_ns")
        if not isinstance(timestamp, int) or timestamp <= last_timestamp.get(row["mount"], 0):
            raise ValueError("invalid/non-monotonic timestamp")
        last_timestamp[row["mount"]] = timestamp
        overlay = cv2.resize(rgb, (256, 192), interpolation=cv2.INTER_AREA)
        small_tags = cv2.resize(tags, (256, 192), interpolation=cv2.INTER_NEAREST)
        tint = overlay.copy()
        tint[small_tags == 24] = (255, 255, 0)
        tint[small_tags == 14] = (255, 0, 255)
        overlay = cv2.addWeighted(overlay, 0.65, tint, 0.35, 0)
        cv2.putText(overlay, f"{row['mount']} f{frame} road={roadline}", (4, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
        thumbnails[(row["sample_id"], row["mount"])] = overlay
        audited.append({"sample_id": row["sample_id"], "mount": row["mount"],
                        "frame": frame, "roadline_pixels": roadline, "car_pixels": car})

    ordered_ids = [f"development__curve__right__cross_return__s301__f{frame:03d}"
                   for frame in protocol["frames"]]
    sheet = np.vstack([
        np.hstack([thumbnails[(sample_id, mount)] for mount in protocol["mounts"]])
        for sample_id in ordered_ids
    ])
    output.mkdir(parents=True)
    image_path = output / "contact_sheet_v1.jpg"
    if not cv2.imwrite(str(image_path), sheet):
        raise RuntimeError("contact sheet write failed")
    result = {
        "schema": "quan-near-wheel-capture-audit-v1",
        "status": "structural_pass_visual_review_required",
        "claim_scope": "Hash/shape/sensor-tag structure only; no tire-stripe identity or crossing labels",
        "capture_report_path": str(report_path),
        "capture_report_sha256": sha256(report_path),
        "protocol_sha256": sha256(protocol_path),
        "rows_verified": len(audited),
        "mounts": list(protocol["mounts"]),
        "contact_sheet_path": str(image_path),
        "contact_sheet_sha256": sha256(image_path),
        "visual_gate": "not_reviewed",
        "crossing_labels": 0,
        "warnings_enabled": False,
        "rows": audited,
    }
    (output / "audit_v1.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.protocol, args.report, args.output)
    print(json.dumps({key: result[key] for key in
                      ("status", "rows_verified", "visual_gate", "crossing_labels")}))


if __name__ == "__main__":
    main()
