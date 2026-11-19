"""Copy the fold files one machine's D4 jobs train on. Bytes only; images are not decoded.

Usage:
  python a73_d4_pack_subset.py --pack <full pack dir> --jobs jobs.json
      --machine m2_friend --out <dir> [--zip]

Reads that machine's fold jobs and calls ``train_items`` for mask on and mask off.
Copies human images and labels for those train folds, silver ``s/`` and ``s_maskon/``
images and labels allowed on those folds, ``bdd_rfs_names.txt``, and
``pack_index.json`` plus ``pack_index.json.sha256.json`` unchanged.
Refuses to overwrite ``--out``. ``--zip`` writes a stored ``<out>.zip`` and sidecar.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

from a73_d4_pack import file_sha256, refuse_overwrite, train_items

SHARED = (
    "bdd_rfs_names.txt",
    "pack_index.json",
    "pack_index.json.sha256.json",
)


def _dump(path: Path, payload) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _safe_stem(stem: str) -> str:
    text = str(stem)
    if not text or text in (".", "..") or "/" in text or "\\" in text:
        raise SystemExit("unsafe stem %r" % text)
    return text


def train_folds_for_machine(doc: dict, machine: str) -> list[str]:
    """Train folds of this machine's fold jobs, in jobs.json order. Smoke jobs have no fold."""
    folds: list[str] = []
    seen: set[str] = set()
    for job in doc.get("jobs") or []:
        if job.get("machine") != machine or "fold" not in job:
            continue
        fold = str(job["fold"])
        if fold not in seen:
            seen.add(fold)
            folds.append(fold)
    if not folds:
        raise SystemExit("no fold jobs for machine %s" % machine)
    return folds


def stems_for_folds(index: dict, folds: list[str]) -> tuple[list[str], list[str]]:
    """Union of ``train_items`` over each train fold with mask on and mask off."""
    human: list[str] = []
    silver: list[str] = []
    seen_h: set[str] = set()
    seen_s: set[str] = set()
    for fold in folds:
        for mask in (True, False):
            h_stems, s_stems = train_items(index, fold, mask)
            for stem in h_stems:
                if stem not in seen_h:
                    seen_h.add(stem)
                    human.append(stem)
            for stem in s_stems:
                if stem not in seen_s:
                    seen_s.add(stem)
                    silver.append(stem)
    return human, silver


def excluded_categories(index: dict, folds: list[str]) -> list[str]:
    """Categories present in the full index and left out of this subset."""
    train = set(folds)
    cats: list[str] = []
    other = sorted({
        str(item.get("fold"))
        for item in index.get("human") or []
        if str(item.get("fold")) not in train
    })
    for fold in other:
        cats.append("human_fold_%s" % fold)
    for fold in folds:
        excluded = False
        for item in index.get("silver") or []:
            raw = item.get("excluded_from_folds")
            if raw is None:
                continue
            if fold in [str(value) for value in raw]:
                excluded = True
                break
        if excluded:
            cats.append("silver_excluded_from_%s" % fold)
    return cats


def required_rels(human: list[str], silver: list[str]) -> list[str]:
    rels: list[str] = []
    for stem in human:
        stem = _safe_stem(stem)
        rels.append("images/h/%s.jpg" % stem)
        rels.append("labels/h/%s.txt" % stem)
    for stem in silver:
        stem = _safe_stem(stem)
        for split in ("s", "s_maskon"):
            rels.append("images/%s/%s.jpg" % (split, stem))
            rels.append("labels/%s/%s.txt" % (split, stem))
    rels.extend(SHARED)
    return rels


def file_counts(n_human: int, n_silver: int) -> dict[str, int]:
    return {
        "human_images": n_human,
        "human_labels": n_human,
        "silver_s_images": n_silver,
        "silver_s_labels": n_silver,
        "silver_s_maskon_images": n_silver,
        "silver_s_maskon_labels": n_silver,
        "bdd_rfs_names": 1,
        "pack_index": 1,
        "pack_index_sha256": 1,
    }


def _copy_verified(src: Path, dst: Path) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    src_hash = hashlib.sha256()
    with src.open("rb") as handle, dst.open("wb") as out:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            src_hash.update(chunk)
            out.write(chunk)
    copied = file_sha256(dst)
    want = src_hash.hexdigest()
    if copied != want:
        raise SystemExit("sha256 mismatch after copy %s: %s != %s" % (dst.name, copied, want))
    return dst.stat().st_size


def _write_stored_zip(src: Path, dest: Path) -> None:
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_STORED) as archive:
        for path in sorted(item for item in src.rglob("*") if item.is_file()):
            arcname = Path(src.name) / path.relative_to(src)
            archive.write(path, arcname.as_posix())


def build_subset(pack: Path, jobs_path: Path, machine: str, out: Path, zip_pack: bool = False) -> dict:
    pack = Path(pack)
    out = Path(out)
    index_path = pack / "pack_index.json"
    side_path = pack / "pack_index.json.sha256.json"
    if not index_path.is_file() or not side_path.is_file():
        raise SystemExit("missing needed file: pack_index.json")
    doc = json.loads(Path(jobs_path).read_text(encoding="utf-8"))
    folds = train_folds_for_machine(doc, machine)
    index = json.loads(index_path.read_text(encoding="utf-8"))
    side = json.loads(side_path.read_text(encoding="utf-8"))
    index_sha = str(side["sha256"]).lower()
    if file_sha256(index_path) != index_sha:
        raise SystemExit("pack_index.json sha256 does not match its sidecar")
    human, silver = stems_for_folds(index, folds)
    rels = required_rels(human, silver)
    missing = [rel for rel in rels if not (pack / rel).is_file()]
    if missing:
        raise SystemExit("missing needed file: %s" % missing[0])
    zip_path = Path(str(out) + ".zip")
    zip_side = Path(str(out) + ".zip.sha256.json")
    refuse_overwrite(out)
    if zip_pack:
        refuse_overwrite(zip_path)
        refuse_overwrite(zip_side)
    counts = file_counts(len(human), len(silver))
    if sum(counts.values()) != len(rels):
        raise SystemExit("file count mismatch")
    total = 0
    out.mkdir(parents=True)
    n_rels = len(rels)
    for copied_n, rel in enumerate(rels, 1):
        total += _copy_verified(pack / rel, out / rel)
        if copied_n % 2000 == 0 or copied_n == n_rels:
            print("copied %d/%d bytes %d" % (copied_n, n_rels, total), file=sys.stderr, flush=True)
    manifest = {
        "machine": machine,
        "train_folds": list(folds),
        "file_counts": counts,
        "total_bytes": total,
        "source_pack_sha256": index_sha,
        "excluded_categories": excluded_categories(index, folds),
    }
    _dump(out / "subset_manifest.json", manifest)
    summary = dict(manifest)
    if zip_pack:
        _write_stored_zip(out, zip_path)
        sidecar = {
            "zip": zip_path.name,
            "bytes": zip_path.stat().st_size,
            "sha256": file_sha256(zip_path),
            "counts": counts,
        }
        _dump(zip_side, sidecar)
        summary["zip"] = sidecar
    print(json.dumps({
        "out": str(out),
        "machine": machine,
        "train_folds": list(folds),
        "file_counts": counts,
        "total_bytes": total,
        "source_pack_sha256": index_sha,
        "excluded_categories": manifest["excluded_categories"],
    }))
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Copy one machine's D4 train-fold files from a full pack")
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--machine", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--zip", action="store_true")
    args = parser.parse_args(argv)
    build_subset(args.pack, args.jobs, args.machine, args.out, args.zip)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
