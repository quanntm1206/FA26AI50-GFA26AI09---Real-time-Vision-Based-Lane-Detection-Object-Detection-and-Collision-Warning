"""D4 fine-tune from a blurred pack plus a BDD RFS name list.

Usage:
  python train_d4.py --job <id> --jobs jobs.json --pack /data/d4_pack
      --bdd /data/bdd100k_det_yolo --parent /in/d1_rfs_best.pt
      --out /out/results/<id> [--resume] [--smoke] [--batch N] [--workers 4]

Never overwrites an existing result.json. Does not import torch or ultralytics
until a real train call (tests monkeypatch ``load_yolo``).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

OOM_BATCHES = (16, 12, 8)


def _bootstrap() -> None:
    root = Path(__file__).resolve().parents[2]
    for rel in ("dataset/a73", "machine"):
        entry = str(root / rel)
        if entry not in sys.path:
            sys.path.insert(0, entry)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def next_oom_batch(current: int) -> int | None:
    """Next lower CUDA batch from (16, 12, 8), or None when ``current`` is at the floor."""
    for batch in OOM_BATCHES:
        if batch < int(current):
            return batch
    return None


def oom_batch_plan(start: int) -> list[int]:
    """Batches to try, beginning at ``start`` and stepping down with ``next_oom_batch``."""
    plan = [int(start)]
    nxt = next_oom_batch(plan[-1])
    while nxt is not None:
        plan.append(nxt)
        nxt = next_oom_batch(plan[-1])
    return plan


def is_cuda_oom(exc: BaseException) -> bool:
    if type(exc).__name__ == "OutOfMemoryError":
        return True
    text = str(exc).lower()
    return "cuda" in text and "out of memory" in text


def load_yolo(weights: Path):
    from ultralytics import YOLO

    return YOLO(str(weights))


def environment() -> dict:
    _bootstrap()
    import train_handoff

    return train_handoff.environment()


def git_commit() -> str:
    marker = Path("/repo/GIT_COMMIT")
    if marker.is_file():
        return marker.read_text(encoding="utf-8").strip()
    return "unknown"


def pip_freeze_sha256() -> str:
    proc = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"],
        check=True,
        capture_output=True,
        text=True,
    )
    return hashlib.sha256(proc.stdout.encode("utf-8")).hexdigest()


def gpu_name() -> str:
    import torch

    if not torch.cuda.is_available():
        return "cpu"
    return str(torch.cuda.get_device_name(0))


def _empty_cuda_cache() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        return


def dataset_pack_sha256(pack: Path) -> str:
    side = Path(pack) / "pack_index.json.sha256.json"
    if not side.is_file():
        raise SystemExit("missing pack_index.json sidecar %s" % side)
    return str(json.loads(side.read_text(encoding="utf-8"))["sha256"])


def _find_job(doc: dict, job_id: str) -> dict:
    for job in doc.get("jobs") or []:
        if job.get("id") == job_id:
            return job
    raise SystemExit("unknown job %s" % job_id)


def _require_pack_file(pack: Path, rel: str) -> None:
    if not (Path(pack) / rel).is_file():
        raise SystemExit("missing needed file: %s" % rel)


def compose_train_lines(
    pack: Path,
    bdd: Path,
    train_fold: str,
    mask: bool,
    h_repeat: int,
    s_repeat: int,
) -> tuple[list[str], list[str], list[str]]:
    """BDD RFS paths, then each human train stem ``h_repeat`` times, then each allowed silver stem ``s_repeat`` times."""
    _bootstrap()
    from a73_d4_pack import silver_subdir, train_items

    pack = Path(pack)
    _require_pack_file(pack, "pack_index.json")
    _require_pack_file(pack, "bdd_rfs_names.txt")
    index = json.loads((pack / "pack_index.json").read_text(encoding="utf-8"))
    h_stems, s_stems = train_items(index, train_fold, mask)
    for stem in h_stems:
        _require_pack_file(pack, "images/h/%s.jpg" % stem)
        _require_pack_file(pack, "labels/h/%s.txt" % stem)
    silver_split = silver_subdir(mask)
    for stem in s_stems:
        _require_pack_file(pack, "images/%s/%s.jpg" % (silver_split, stem))
        _require_pack_file(pack, "labels/%s/%s.txt" % (silver_split, stem))
    names: list[str] = []
    for line in (pack / "bdd_rfs_names.txt").read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            names.append(stripped)
    bdd_root = Path(bdd).as_posix().rstrip("/")
    lines = ["%s/images/train/%s" % (bdd_root, name) for name in names]
    human_root = "%s/images/h" % Path(pack).as_posix().rstrip("/")
    for stem in h_stems:
        lines.extend(["%s/%s.jpg" % (human_root, stem)] * int(h_repeat))
    silver_root = "%s/images/%s" % (Path(pack).as_posix().rstrip("/"), silver_split)
    for stem in s_stems:
        lines.extend(["%s/%s.jpg" % (silver_root, stem)] * int(s_repeat))
    return lines, h_stems, s_stems


def small_car_lines(bdd: Path, names: list[str], repeat: int, max_h: float, min_n: int) -> list[str]:
    """Extra BDD train lines: every distinct name whose YOLO label has >= ``min_n`` cars (class 2) with normalised height
    < ``max_h`` is added ``repeat`` more times (W2 R3: keep far-car recall while fine-tuning on Vietnamese data)."""
    if repeat <= 0:
        return []
    bdd_root = Path(bdd).as_posix().rstrip("/")
    out: list[str] = []
    for name in sorted(set(names)):
        lab = Path(bdd) / "labels" / "train" / (Path(name).stem + ".txt")
        if not lab.is_file():
            continue
        n = 0
        for row in lab.read_text(encoding="utf-8").splitlines():
            parts = row.split()
            if len(parts) >= 5 and parts[0] == "2" and float(parts[4]) < max_h:
                n += 1
        if n >= min_n:
            out.extend(["%s/images/train/%s" % (bdd_root, name)] * int(repeat))
    return out


def write_data_yaml(path: Path, train_list: Path, bdd: Path) -> None:
    _bootstrap()
    from a73_silver_pack import BDD_10

    names = "\n".join("  %d: %s" % (i, name) for i, name in enumerate(BDD_10))
    text = (
        "train: %s\n"
        "val: %s/images/val\n"
        "nc: 10\n"
        "names:\n"
        "%s\n"
    ) % (Path(train_list).as_posix(), Path(bdd).as_posix().rstrip("/"), names)
    path.write_text(text, encoding="utf-8", newline="\n")


def _metrics_val(metrics, names) -> dict:
    _bootstrap()
    from train_handoff import _ap, _per_class

    box = getattr(metrics, "box", None)
    if box is not None and hasattr(box, "map50"):
        ap_index = getattr(box, "ap_class_index", None)
        if ap_index is None:
            ap_index = getattr(metrics, "ap_class_index", []) or []
        per = _per_class(box, ap_index, names) if ap_index is not None else {}
        return {**_ap(box), "per_class_mAP50_95": per}
    raw = getattr(metrics, "results_dict", None) or {}
    if not isinstance(raw, dict):
        return {}
    return {
        str(key): float(value)
        for key, value in raw.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }


def recipe_classes(recipe: dict) -> list[int] | None:
    """Optional class-id subset to train on (Ultralytics ``classes`` label filter); the 10-class head is unchanged."""
    raw = recipe.get("classes")
    if raw is None:
        return None
    ok = isinstance(raw, list) and raw and all(isinstance(c, int) and not isinstance(c, bool) and 0 <= c <= 9 for c in raw)
    if not ok or len(set(raw)) != len(raw):
        raise SystemExit("bad recipe classes %r; expected unique class ids 0..9" % (raw,))
    return sorted(raw)


def _fit(parent: Path, data_yaml: Path, out: Path, recipe: dict, batch: int, workers: int, smoke: bool, resume: bool):
    if resume:
        last = out / "weights" / "last.pt"
        if not last.is_file():
            raise SystemExit("missing %s" % last)
        model = load_yolo(last)
        model.train(resume=True, batch=int(batch), workers=int(workers))
        return model
    if recipe.get("model_yaml"):   # other architecture (e.g. yolov8s-p2.yaml): parent weights transferred where shapes match
        model = load_yolo(Path(recipe["model_yaml"])).load(str(parent))
    else:
        model = load_yolo(parent)
    kwargs = {
        "data": str(data_yaml),
        "epochs": 1 if smoke else int(recipe["epochs"]),
        "lr0": float(recipe["lr0"]),
        "imgsz": int(recipe["imgsz"]),
        "batch": int(batch),
        "patience": int(recipe["patience"]),
        "optimizer": recipe["optimizer"],
        "seed": int(recipe["seed"]),
        "deterministic": bool(recipe["deterministic"]),
        "workers": int(workers),
        "project": str(out.parent),
        "name": out.name,
        "exist_ok": True,
    }
    if smoke:
        kwargs["fraction"] = 0.01
    classes = recipe_classes(recipe)
    if classes is not None:
        kwargs["classes"] = classes
    model.train(**kwargs)
    return model


def _other_fold(fold: str) -> str:
    if fold == "A":
        return "B"
    if fold == "B":
        return "A"
    raise SystemExit("job fold must be A or B, got %s" % fold)


def train_d4(
    *,
    job_id: str,
    jobs_path: Path,
    pack: Path,
    bdd: Path,
    parent: Path,
    out: Path,
    resume: bool = False,
    smoke: bool = False,
    batch: int | None = None,
    workers: int = 4,
    finalize: bool = False,
) -> dict:
    """``finalize``: training already finished (weights/best.pt + results.csv) but the process died before result.json
    (e.g. host RAM kill during the final val). No training: re-run only the final val + result.json."""
    out = Path(out)
    result_path = out / "result.json"
    if result_path.exists():
        raise SystemExit("refusing to overwrite %s" % result_path)
    if not Path(parent).is_file():
        raise SystemExit("missing parent weights %s" % parent)
    doc = json.loads(Path(jobs_path).read_text(encoding="utf-8"))
    job = _find_job(doc, job_id)
    recipe = dict(job["recipe"])
    train_fold = str(job["fold"])
    test_fold = _other_fold(train_fold)
    mask = bool(recipe["ignore_mask"])
    h_repeat = int(recipe["h_repeat"])
    s_repeat = int(recipe["s_repeat"])
    classes = recipe_classes(recipe)
    lines, h_stems, s_stems = compose_train_lines(pack, bdd, train_fold, mask, h_repeat, s_repeat)
    small = small_car_lines(bdd, [Path(x).name for x in lines if "/images/train/" in x],
                            int(recipe.get("bdd_small_car_repeat", 0)), float(recipe.get("small_car_max_h", 0.046)),
                            int(recipe.get("small_car_min_n", 2)))
    lines = lines + small
    out.mkdir(parents=True, exist_ok=True)
    list_path = out / "train_list.txt"
    data_yaml = out / "data.yaml"
    if finalize:
        if not ((out / "weights" / "best.pt").is_file() and (out / "results.csv").is_file() and list_path.is_file()):
            raise SystemExit("finalize needs weights/best.pt, results.csv and train_list.txt in %s" % out)
        if list_path.read_text(encoding="utf-8").splitlines() != lines:
            raise SystemExit("finalize: %s differs from the job's train list" % list_path)
    else:
        list_path.write_text("".join(line + "\n" for line in lines), encoding="utf-8", newline="\n")
        write_data_yaml(data_yaml, list_path, bdd)
    start = int(recipe["batch"] if batch is None else batch)
    plan = [start] if finalize else oom_batch_plan(start)
    overrides: dict = {}
    used = start if finalize else None
    t0 = time.time()
    for index, trial in enumerate([] if finalize else plan):
        try:
            _fit(Path(parent), data_yaml, out, recipe, trial, workers, smoke, resume)
            used = trial
            break
        except Exception as exc:  # noqa: BLE001 - only CUDA OOM is retried
            if not is_cuda_oom(exc) or index + 1 == len(plan):
                raise
            _empty_cuda_cache()
    if used is None:
        raise SystemExit("training did not produce a batch")
    if used != plan[0]:
        overrides["batch"] = {"protocol": int(recipe["batch"]), "used": int(used), "reason": "CUDA OOM"}
    elif int(used) != int(recipe["batch"]):   # --batch given up front (e.g. 8 GB GPU); nbs=64 keeps the effective batch
        overrides["batch"] = {"protocol": int(recipe["batch"]), "used": int(used), "reason": "declared --batch"}
    best = out / "weights" / "best.pt"
    if not best.is_file():
        raise SystemExit("missing %s" % best)
    best_model = load_yolo(best)
    val_kwargs = {"classes": classes} if classes is not None else {}
    metrics = best_model.val(
        data=str(data_yaml),
        split="val",
        imgsz=int(recipe["imgsz"]),
        batch=int(used),
        workers=int(workers),
        plots=False,
        **val_kwargs,
    )
    train_s = time.time() - t0
    names = getattr(best_model, "names", {})
    result = {
        "schema": "object-rv2-result-v1",
        "model": "d4",
        "smoke": bool(smoke),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "environment": environment(),
        "overrides": overrides,
        "data_yaml": str(data_yaml),
        "best_pt": {"path": str(best), "bytes": best.stat().st_size, "sha256": file_sha256(best)},
        "train_wall_s": None if finalize else round(train_s, 1),
        "metrics_val": _metrics_val(metrics, names),
        "experiment": {
            "name": "d4",
            "job": job_id,
            "fold_train": train_fold,
            "fold_test": test_fold,
            "ignore_mask": mask,
            "h_repeat": h_repeat,
            "s_repeat": s_repeat,
            "n_train_lines": len(lines),
            "n_h": len(h_stems),
            "n_s": len(s_stems),
            "classes": classes,
            **({"model_yaml": recipe["model_yaml"]} if recipe.get("model_yaml") else {}),
            **({"n_small_car_lines": len(small)} if recipe.get("bdd_small_car_repeat") else {}),
        },
        "parent_best_pt_sha256": file_sha256(parent),
        "dataset_pack_sha256": dataset_pack_sha256(pack),
        "git_commit": git_commit(),
        "pip_freeze_sha256": pip_freeze_sha256(),
        "gpu": gpu_name(),
    }
    if finalize:
        result["finalized"] = {"reason": "process killed after training, before result.json; final val re-run on the "
                                         "existing best.pt", "val_workers": int(workers),
                               "epochs_in_results_csv": len((out / "results.csv").read_text(encoding="utf-8").splitlines()) - 1}
    result_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps({"result": str(result_path), "n_train_lines": len(lines)}))
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train one D4 job from a blurred pack")
    parser.add_argument("--job", required=True)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--bdd", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--finalize", action="store_true",
                        help="no training: final val + result.json from an existing best.pt (after a kill)")
    args = parser.parse_args(argv)
    train_d4(
        job_id=args.job,
        jobs_path=args.jobs,
        pack=args.pack,
        bdd=args.bdd,
        parent=args.parent,
        out=args.out,
        resume=bool(args.resume),
        smoke=bool(args.smoke),
        batch=args.batch,
        workers=int(args.workers),
        finalize=bool(args.finalize),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
