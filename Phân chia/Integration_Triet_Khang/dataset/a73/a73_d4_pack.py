"""Blurred D4 training pack: human fold images, silver images, and an ignore-masked copy.

Usage:
  python a73_d4_pack.py --human H1 --silver S3 --anon-h AH --anon-s AS
      --bdd-rfs-list train_rfs.txt --long-side 1280 --out PACK [--zip]

Every image must match an anonymizer manifest row (sha256 == out_sha256). A miss
exits 2 and lists the frames. YOLO labels are normalized and are copied unchanged.
Ignore boxes are scaled with the image. Refuses to overwrite ``--out``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

from a73_human_pack import label_filename
from a73_silver_pack import refuse_overwrite
from a73_silver_v3 import frame_stem

JPEG_QUALITY = 95


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def silver_subdir(mask: bool) -> str:
    """Image directory under ``images/`` for silver frames. True selects the ignore-filled copy."""
    return "s_maskon" if mask else "s"


def train_items(index: dict, train_fold: str, mask: bool) -> tuple[list[str], list[str]]:
    """Human stems in ``train_fold`` and silver stems allowed in that training run.

    A run trains on fold T and tests on the other fold U. Silver with U in
    ``eval_near`` lists T in ``excluded_from_folds`` and is not returned.
    ``mask`` selects ``s_maskon`` vs ``s`` at train time and does not change
    the stem set.
    """
    if mask not in (True, False):
        raise ValueError("mask must be a bool")
    train_fold = str(train_fold)
    if train_fold not in ("A", "B"):
        raise ValueError("train_fold must be A or B")
    test_fold = "B" if train_fold == "A" else "A"
    h_stems = [str(item["stem"]) for item in index.get("human") or [] if str(item.get("fold")) == train_fold]
    s_stems = []
    for item in index.get("silver") or []:
        if "excluded_from_folds" not in item:
            raise AssertionError("silver stem %s missing excluded_from_folds" % item.get("stem"))
        excluded = [str(fold) for fold in item["excluded_from_folds"]]
        if train_fold in excluded:
            continue
        s_stems.append(str(item["stem"]))
    test_human = {str(item["stem"]) for item in index.get("human") or [] if str(item.get("fold")) == test_fold}
    if test_human.intersection(h_stems):
        raise AssertionError("human test-fold stems entered the train set: %s" % sorted(test_human.intersection(h_stems)))
    excluded_silver = {
        str(item["stem"])
        for item in index.get("silver") or []
        if train_fold in [str(fold) for fold in item["excluded_from_folds"]]
    }
    if excluded_silver.intersection(s_stems):
        raise AssertionError("excluded silver stems entered the train set: %s" % sorted(excluded_silver.intersection(s_stems)))
    return h_stems, s_stems


def resize_long_side(image: np.ndarray, long_side: int) -> tuple[np.ndarray, float, float]:
    """Shrink so the long side equals ``long_side``. Never upscales. Returns (image, scale_x, scale_y)."""
    height, width = image.shape[:2]
    long_side = int(long_side)
    if max(height, width) <= long_side:
        return image, 1.0, 1.0
    if width >= height:
        new_w = long_side
        new_h = max(1, int(round(height * (long_side / float(width)))))
    else:
        new_h = long_side
        new_w = max(1, int(round(width * (long_side / float(height)))))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, new_w / float(width), new_h / float(height)


def apply_ignore_mask(image: np.ndarray, boxes: list[list[float]]) -> np.ndarray:
    """Fill each ignore box with the image's per-channel mean. Pixels outside the boxes stay put."""
    painted = image.copy()
    if not boxes:
        return painted
    flat = painted.reshape(-1, painted.shape[2]).astype(np.float64)
    colour = np.round(flat.mean(axis=0)).astype(painted.dtype)
    height, width = painted.shape[:2]
    for box in boxes:
        x1, y1, x2, y2 = (float(v) for v in box[:4])
        left = max(0, min(width, int(np.floor(x1))))
        top = max(0, min(height, int(np.floor(y1))))
        right = max(0, min(width, int(np.ceil(x2))))
        bottom = max(0, min(height, int(np.ceil(y2))))
        if right <= left or bottom <= top:
            continue
        painted[top:bottom, left:right] = colour
    return painted


def _read_bgr(path: Path) -> np.ndarray:
    raw = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit("cannot decode %s" % path)
    return image


def _write_jpeg(path: Path, image: np.ndarray) -> None:
    ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
    if not ok:
        raise SystemExit("cannot encode %s" % path)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded.tofile(str(path))


def _load_manifest(anon: Path) -> dict[str, str]:
    path = anon / "manifest.jsonl"
    if not path.is_file():
        return {}
    found: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        found[str(row["frame_file"])] = str(row["out_sha256"]).lower()
    return found


def _verified(anon: Path, frame_file: str, manifest: dict[str, str]) -> bool:
    want = manifest.get(frame_file)
    path = anon / "images" / Path(frame_file)
    if want is None or not path.is_file():
        return False
    return file_sha256(path).lower() == want


def _refuse_unverified(frames: list[str]) -> None:
    print("refusing unblurred or unverified frames:", file=sys.stderr)
    for frame_file in frames:
        print(frame_file, file=sys.stderr)
    raise SystemExit(2)


def _dump(path: Path, payload) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _label_text(path: Path) -> str:
    if not path.is_file():
        raise SystemExit("missing label file %s" % path)
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\r", "\n")
    if text and not text.endswith("\n"):
        text += "\n"
    return text


def _scale_box(xyxy: list[float], scale_x: float, scale_y: float) -> list[float]:
    x1, y1, x2, y2 = (float(v) for v in xyxy[:4])
    return [x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y]


def _human_records(human: Path) -> list[dict]:
    doc = _read_json(human / "frames.json")
    frames = doc["frames"] if isinstance(doc, dict) and "frames" in doc else doc
    if not isinstance(frames, dict):
        raise SystemExit("%s frames.json must be the human-pack object" % human)
    records = []
    for frame_file, info in frames.items():
        records.append({
            "frame_file": str(frame_file),
            "stem": frame_stem(str(frame_file)),
            "group": str(info["group"]),
            "fold": str(info["fold"]),
        })
    return records


def _silver_records(silver: Path) -> list[dict]:
    rows = _read_json(silver / "frames.json")
    if not isinstance(rows, list):
        raise SystemExit("%s frames.json must be a list" % silver)
    records = []
    for row in rows:
        frame_file = str(row["frame_file"])
        stem = frame_stem(frame_file)
        stated = row.get("stem")
        if stated is not None and str(stated) != stem:
            raise SystemExit("stem mismatch for %s: %s != %s" % (frame_file, stated, stem))
        raw = row.get("excluded_from_folds")
        if not isinstance(raw, list):
            raise SystemExit("missing excluded_from_folds for %s" % frame_file)
        excluded = sorted({str(fold) for fold in raw})
        if any(fold not in ("A", "B") for fold in excluded):
            raise SystemExit("excluded_from_folds must be A/B for %s" % frame_file)
        records.append({
            "frame_file": frame_file,
            "stem": stem,
            "group": str(row["session_group"]),
            "excluded_from_folds": excluded,
        })
    return records


def _bdd_names(path: Path) -> list[str]:
    names: list[str] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            names.append(Path(stripped.replace("\\", "/")).name)
    return names


def _write_stored_zip(src: Path, dest: Path) -> None:
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_STORED) as archive:
        for path in sorted(item for item in src.rglob("*") if item.is_file()):
            arcname = Path(src.name) / path.relative_to(src)
            archive.write(path, arcname.as_posix())


def build_d4_pack(
    human: Path,
    silver: Path,
    anon_h: Path,
    anon_s: Path,
    bdd_rfs_list: Path,
    out: Path,
    long_side: int = 1280,
    zip_pack: bool = False,
) -> dict:
    human = Path(human)
    silver = Path(silver)
    anon_h = Path(anon_h)
    anon_s = Path(anon_s)
    out = Path(out)
    refuse_overwrite(out)
    zip_path = Path(str(out) + ".zip")
    zip_side = Path(str(out) + ".zip.sha256.json")
    if zip_pack:
        refuse_overwrite(zip_path)
        refuse_overwrite(zip_side)
    human_rows = _human_records(human)
    silver_rows = _silver_records(silver)
    manifest_h = _load_manifest(anon_h)
    manifest_s = _load_manifest(anon_s)
    bad: list[str] = []
    for row in human_rows:
        if not _verified(anon_h, row["frame_file"], manifest_h):
            bad.append(row["frame_file"])
    for row in silver_rows:
        if not _verified(anon_s, row["frame_file"], manifest_s):
            bad.append(row["frame_file"])
    if bad:
        _refuse_unverified(bad)
    folds_doc = _read_json(human / "folds.json")
    folds = {
        "A": [str(item) for item in (folds_doc.get("A") or [])],
        "B": [str(item) for item in (folds_doc.get("B") or [])],
    }
    names = _bdd_names(bdd_rfs_list)
    out.mkdir(parents=True)
    for split in ("h", "s", "s_maskon"):
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)
    human_index = []
    for row in human_rows:
        image = _read_bgr(anon_h / "images" / Path(row["frame_file"]))
        resized, _, _ = resize_long_side(image, long_side)
        _write_jpeg(out / "images" / "h" / (row["stem"] + ".jpg"), resized)
        text = _label_text(human / "labels" / label_filename(row["frame_file"]))
        (out / "labels" / "h" / (row["stem"] + ".txt")).write_text(text, encoding="utf-8", newline="\n")
        human_index.append({"stem": row["stem"], "group": row["group"], "fold": row["fold"]})
    silver_index = []
    for row in silver_rows:
        image = _read_bgr(anon_s / "images" / Path(row["frame_file"]))
        resized, scale_x, scale_y = resize_long_side(image, long_side)
        ignore_path = silver / "ignore" / (row["stem"] + ".json")
        if not ignore_path.is_file():
            raise SystemExit("missing ignore file %s" % ignore_path)
        ignore = _read_json(ignore_path)
        if not isinstance(ignore, list):
            raise SystemExit("ignore file %s must be a list" % ignore_path)
        scaled = [_scale_box(box, scale_x, scale_y) for box in ignore]
        masked = apply_ignore_mask(resized, scaled)
        stem_jpg = row["stem"] + ".jpg"
        _write_jpeg(out / "images" / "s" / stem_jpg, resized)
        _write_jpeg(out / "images" / "s_maskon" / stem_jpg, masked)
        text = _label_text(silver / "labels" / (row["stem"] + ".txt"))
        (out / "labels" / "s" / (row["stem"] + ".txt")).write_text(text, encoding="utf-8", newline="\n")
        (out / "labels" / "s_maskon" / (row["stem"] + ".txt")).write_text(text, encoding="utf-8", newline="\n")
        silver_index.append({
            "stem": row["stem"],
            "group": row["group"],
            "excluded_from_folds": list(row["excluded_from_folds"]),
        })
    (out / "bdd_rfs_names.txt").write_text(
        "".join(name + "\n" for name in names),
        encoding="utf-8",
        newline="\n",
    )
    counts = {"human": len(human_index), "silver": len(silver_index), "bdd_rfs": len(names)}
    index = {
        "schema": "d4-pack-v1",
        "folds": folds,
        "human": human_index,
        "silver": silver_index,
        "counts": counts,
        "inputs_sha256": {
            "human_frames": file_sha256(human / "frames.json"),
            "human_folds": file_sha256(human / "folds.json"),
            "silver_frames": file_sha256(silver / "frames.json"),
            "anon_h_manifest": file_sha256(anon_h / "manifest.jsonl"),
            "anon_s_manifest": file_sha256(anon_s / "manifest.jsonl"),
            "bdd_rfs_list": file_sha256(bdd_rfs_list),
        },
    }
    index_path = out / "pack_index.json"
    _dump(index_path, index)
    side = {
        "file": "pack_index.json",
        "sha256": file_sha256(index_path),
    }
    _dump(out / "pack_index.json.sha256.json", side)
    if zip_pack:
        _write_stored_zip(out, zip_path)
        side_zip = {
            "zip": zip_path.name,
            "bytes": zip_path.stat().st_size,
            "sha256": file_sha256(zip_path),
            "counts": counts,
        }
        _dump(zip_side, side_zip)
    print(json.dumps({"wrote": str(out), "counts": counts}))
    return index


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a blurred D4 detection pack")
    parser.add_argument("--human", type=Path, required=True)
    parser.add_argument("--silver", type=Path, required=True)
    parser.add_argument("--anon-h", type=Path, required=True)
    parser.add_argument("--anon-s", type=Path, required=True)
    parser.add_argument("--bdd-rfs-list", type=Path, required=True)
    parser.add_argument("--long-side", type=int, default=1280)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--zip", action="store_true")
    args = parser.parse_args(argv)
    build_d4_pack(
        args.human,
        args.silver,
        args.anon_h,
        args.anon_s,
        args.bdd_rfs_list,
        args.out,
        args.long_side,
        args.zip,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
